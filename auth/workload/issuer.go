// Copyright 2026 Redpanda Data, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package workload

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ErrExperimentalDisabled is returned by NewIssuer unless the caller passes
// WithExperimentalDPoP.
var ErrExperimentalDisabled = errors.New("workload: DPoP workload tokens are experimental and unreleased; pass WithExperimentalDPoP to enable them")

const (
	grantType           = "client_credentials"
	clientAssertionType = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"

	// maxTokenResponse bounds the token endpoint's response body.
	maxTokenResponse = 1 << 20
	// maxRefreshMargin is how long before expiry a cached token is replaced.
	maxRefreshMargin = 30 * time.Second
	// maxRetryAfter is the longest Retry-After the issuer waits for before it
	// retries a rate-limited token request once. A longer wait comes back as a
	// *TokenError with RetryAfter set.
	maxRetryAfter = 5 * time.Second
	// retryMargin is the time the context must have left after the wait, for
	// the retried request itself.
	retryMargin = time.Second
)

// Option configures an Issuer.
type Option func(*config) error

type config struct {
	experimental bool
	inMesh       bool
	httpClient   *http.Client
}

// WithExperimentalDPoP enables the issuer. The package is unreleased; without
// this option NewIssuer returns ErrExperimentalDisabled and does nothing.
func WithExperimentalDPoP() Option {
	return func(c *config) error {
		c.experimental = true

		return nil
	}
}

// WithInsecureInMesh lets the token URL use plain http on a host that is not
// loopback, such as http://aigw.<namespace>.svc.cluster.local. Use it only in a
// pod inside an Istio ambient mesh, where ztunnel carries the pod's plain http
// in mTLS. Outside such a mesh the service account token and the DPoP proofs
// would cross the network in clear text. The option does not check the host:
// it allows plain http to any host, so pass it only with an in-mesh URL.
// Without this option the token URL must use https, except on a loopback host.
//
// The token URL must still be the URL the issuer expects in each proof's htu
// claim, so the issuer must know the in-mesh URL.
func WithInsecureInMesh() Option {
	return func(c *config) error {
		c.inMesh = true

		return nil
	}
}

// WithHTTPClient sets the client for token requests, for example to configure
// TLS or timeouts. The issuer copies it and refuses redirects from the token
// endpoint, so the service account token is never sent elsewhere.
func WithHTTPClient(client *http.Client) Option {
	return func(c *config) error {
		if client == nil {
			return errors.New("workload: HTTP client must not be nil")
		}

		c.httpClient = client

		return nil
	}
}

// Issuer gets DPoP-bound access tokens from one token endpoint. It keeps the
// endpoint's last DPoP nonce and caches one token per audience until shortly
// before it expires. An Issuer is safe for concurrent use.
type Issuer struct {
	tokenURL      *url.URL
	assertionFile string
	client        *http.Client
	signer        *proofSigner
	now           func() time.Time
	// sleep waits for d or until ctx ends; tests replace it.
	sleep func(ctx context.Context, d time.Duration) error

	nonceMu sync.Mutex
	nonce   string

	tokensMu sync.Mutex
	tokens   map[string]*cachedToken
}

type cachedToken struct {
	// lock is held while a token is read or fetched; a channel so that a
	// waiter can give up when its context ends.
	lock        chan struct{}
	accessToken string
	scope       []string
	refreshAt   time.Time
}

// snapshot returns a copy of the token and its scope, for use after the lock
// is released.
func (c *cachedToken) snapshot() *cachedToken {
	return &cachedToken{accessToken: c.accessToken, scope: slices.Clone(c.scope), refreshAt: c.refreshAt}
}

// set stores the token of resp, requested at requested.
func (c *cachedToken) set(requested time.Time, resp tokenResponse) {
	lifetime := time.Duration(resp.ExpiresIn) * time.Second
	c.accessToken = resp.AccessToken
	c.scope = strings.Fields(resp.Scope)
	c.refreshAt = requested.Add(lifetime - min(maxRefreshMargin, lifetime/2))
}

// NewIssuer returns an issuer for the token endpoint at tokenURL that
// authenticates with the projected service account token in assertionFile.
// The file is read again on every token request. tokenURL must use https,
// except on a loopback host or with WithInsecureInMesh, and must not have a
// query or fragment.
//
// NewIssuer returns ErrExperimentalDisabled unless opts include
// WithExperimentalDPoP. It makes no network requests.
func NewIssuer(tokenURL, assertionFile string, opts ...Option) (*Issuer, error) {
	var cfg config

	for i, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("workload: option %d is nil", i)
		}

		if err := opt(&cfg); err != nil {
			return nil, err
		}
	}

	if !cfg.experimental {
		return nil, ErrExperimentalDisabled
	}

	endpoint, err := parseTokenURL(tokenURL, cfg.inMesh)
	if err != nil {
		return nil, err
	}

	if assertionFile == "" {
		return nil, errors.New("workload: assertion file path must not be empty")
	}

	key, err := processKey()
	if err != nil {
		return nil, fmt.Errorf("workload: generate DPoP key: %w", err)
	}

	signer, err := newProofSigner(key)
	if err != nil {
		return nil, err
	}

	client := &http.Client{}
	if cfg.httpClient != nil {
		*client = *cfg.httpClient
	}

	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return errors.New("workload: token endpoint redirect refused")
	}

	return &Issuer{
		tokenURL:      endpoint,
		assertionFile: assertionFile,
		client:        client,
		signer:        signer,
		now:           time.Now,
		sleep:         sleepContext,
		tokens:        make(map[string]*cachedToken),
	}, nil
}

func parseTokenURL(raw string, inMesh bool) (*url.URL, error) {
	endpoint, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("workload: token URL: %w", err)
	}

	switch {
	case endpoint.Host == "":
		return nil, errors.New("workload: token URL must be absolute")
	case endpoint.User != nil:
		return nil, errors.New("workload: token URL must not have user information")
	case endpoint.RawQuery != "" || endpoint.ForceQuery || endpoint.Fragment != "":
		return nil, errors.New("workload: token URL must not have a query or fragment")
	case endpoint.Scheme == schemeHTTPS:
	case endpoint.Scheme == schemeHTTP && (inMesh || isLoopback(endpoint.Hostname())):
	default:
		return nil, errors.New("workload: token URL must use https, or http with WithInsecureInMesh")
	}

	return endpoint, nil
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}

	ip := net.ParseIP(host)

	return ip != nil && ip.IsLoopback()
}

// TokenError is an OAuth error from the token endpoint (RFC 6749 section 5.2),
// such as invalid_client, invalid_target or invalid_dpop_proof.
type TokenError struct {
	// StatusCode is the HTTP status of the response.
	StatusCode int
	// Code is the OAuth error code; empty when the body was not an OAuth error.
	Code string
	// Description is the server's error_description, if any.
	Description string
	// RetryAfter is the delay from the Retry-After header, or zero if the
	// response had none. The issuer sends it with 429 temporarily_unavailable
	// when a rate limit refuses the request.
	RetryAfter time.Duration
}

func (e *TokenError) Error() string {
	var b strings.Builder

	fmt.Fprintf(&b, "workload: token endpoint returned HTTP %d", e.StatusCode)

	if e.Code != "" {
		b.WriteString(": " + e.Code)
	}

	if e.Description != "" {
		b.WriteString(": " + e.Description)
	}

	if e.RetryAfter > 0 {
		fmt.Fprintf(&b, " (retry after %s)", e.RetryAfter)
	}

	return b.String()
}

// token returns a cached or new access token for audience.
func (i *Issuer) token(ctx context.Context, audience string) (string, error) {
	entry := i.entry(audience)

	select {
	case entry.lock <- struct{}{}:
	case <-ctx.Done():
		return "", ctx.Err()
	}

	defer func() { <-entry.lock }()

	requested := i.now()
	if entry.accessToken != "" && requested.Before(entry.refreshAt) {
		return entry.accessToken, nil
	}

	resp, err := i.request(ctx, audience)
	if err != nil {
		return "", err
	}

	entry.set(requested, resp)

	return entry.accessToken, nil
}

func (i *Issuer) entry(audience string) *cachedToken {
	i.tokensMu.Lock()
	defer i.tokensMu.Unlock()

	entry, ok := i.tokens[audience]
	if !ok {
		entry = &cachedToken{lock: make(chan struct{}, 1)}
		i.tokens[audience] = entry
	}

	return entry
}

func (i *Issuer) lastNonce() string {
	i.nonceMu.Lock()
	defer i.nonceMu.Unlock()

	return i.nonce
}

func (i *Issuer) setNonce(nonce string) {
	i.nonceMu.Lock()
	defer i.nonceMu.Unlock()

	i.nonce = nonce
}

type tokenResponse struct {
	AccessToken string `json:"access_token"`
	TokenType   string `json:"token_type"`
	ExpiresIn   int64  `json:"expires_in"`
	// IssuedTokenType and Scope are in token exchange responses (RFC 8693
	// section 2.2.1).
	IssuedTokenType string `json:"issued_token_type,omitempty"`
	Scope           string `json:"scope,omitempty"`
}

type errorResponse struct {
	Error            string `json:"error"`
	ErrorDescription string `json:"error_description"`
}

// request asks the token endpoint for a token for audience.
func (i *Issuer) request(ctx context.Context, audience string) (tokenResponse, error) {
	assertion, err := i.readAssertion()
	if err != nil {
		return tokenResponse{}, err
	}

	return i.send(ctx, url.Values{
		"grant_type":            {grantType},
		"client_assertion_type": {clientAssertionType},
		"client_assertion":      {assertion},
		"audience":              {audience},
	})
}

// send posts the token request form. It retries once when the endpoint asks
// for a new DPoP nonce, and once after a short Retry-After on 429 when ctx
// allows the wait.
func (i *Issuer) send(ctx context.Context, values url.Values) (tokenResponse, error) {
	form := values.Encode()

	var nonceRetried, rateRetried bool

	for {
		resp, err := i.post(ctx, form)
		if err != nil {
			return tokenResponse{}, err
		}

		if resp.status == http.StatusOK {
			return parseTokenResponse(resp.body)
		}

		tokenErr := &TokenError{StatusCode: resp.status, RetryAfter: resp.retryAfter}

		var oauthErr errorResponse
		if json.Unmarshal(resp.body, &oauthErr) == nil {
			tokenErr.Code = oauthErr.Error
			tokenErr.Description = oauthErr.ErrorDescription
		}

		switch {
		case !nonceRetried && resp.status == http.StatusBadRequest && tokenErr.Code == "use_dpop_nonce" && resp.nonce != "":
			nonceRetried = true

			continue
		case !rateRetried && resp.status == http.StatusTooManyRequests && canWait(ctx, resp.retryAfter):
			rateRetried = true

			if err := i.sleep(ctx, resp.retryAfter); err != nil {
				return tokenResponse{}, errors.Join(tokenErr, err)
			}

			continue
		}

		return tokenResponse{}, tokenErr
	}
}

// canWait reports whether a rate-limited request may wait d and retry: d is
// positive and at most maxRetryAfter, and ctx has retryMargin left after the
// wait.
func canWait(ctx context.Context, d time.Duration) bool {
	if d <= 0 || d > maxRetryAfter {
		return false
	}

	deadline, ok := ctx.Deadline()

	return !ok || time.Until(deadline) > d+retryMargin
}

// sleepContext waits for d, or returns the error of ctx if it ends first.
func sleepContext(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()

	select {
	case <-timer.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// postResponse is one response of the token endpoint.
type postResponse struct {
	status int
	// nonce is the DPoP-Nonce the response carried, if any.
	nonce      string
	retryAfter time.Duration
	body       []byte
}

// post sends one token request with a fresh proof.
func (i *Issuer) post(ctx context.Context, form string) (postResponse, error) {
	proof, err := i.signer.proof(http.MethodPost, i.tokenURL, i.now(), i.lastNonce(), "")
	if err != nil {
		return postResponse{}, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, i.tokenURL.String(), strings.NewReader(form))
	if err != nil {
		return postResponse{}, fmt.Errorf("workload: token request: %w", err)
	}

	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("DPoP", proof)

	resp, err := i.client.Do(req)
	if err != nil {
		return postResponse{}, fmt.Errorf("workload: token request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxTokenResponse))
	if err != nil {
		return postResponse{}, fmt.Errorf("workload: read token response: %w", err)
	}

	nonce := resp.Header.Get("DPoP-Nonce")
	if nonce != "" {
		i.setNonce(nonce)
	}

	return postResponse{
		status:     resp.StatusCode,
		nonce:      nonce,
		retryAfter: parseRetryAfter(resp.Header.Get("Retry-After"), i.now()),
		body:       body,
	}, nil
}

// maxRetryAfterSeconds bounds a Retry-After in seconds so the Duration cannot
// overflow.
const maxRetryAfterSeconds = 1 << 31

// parseRetryAfter returns the delay of a Retry-After header (RFC 9110 section
// 10.2.3): seconds, or an HTTP date after now. It returns zero for an empty,
// invalid or past value.
func parseRetryAfter(value string, now time.Time) time.Duration {
	value = strings.TrimSpace(value)
	if value == "" {
		return 0
	}

	if seconds, err := strconv.ParseInt(value, 10, 64); err == nil {
		if seconds <= 0 {
			return 0
		}

		return time.Duration(min(seconds, maxRetryAfterSeconds)) * time.Second
	}

	if at, err := http.ParseTime(value); err == nil && at.After(now) {
		return at.Sub(now)
	}

	return 0
}

func parseTokenResponse(body []byte) (tokenResponse, error) {
	var token tokenResponse
	if err := json.Unmarshal(body, &token); err != nil {
		return tokenResponse{}, fmt.Errorf("workload: decode token response: %w", err)
	}

	switch {
	case token.AccessToken == "" || !validTokenValue(token.AccessToken):
		return tokenResponse{}, errors.New("workload: token response has no valid access_token")
	case !strings.EqualFold(token.TokenType, "DPoP"):
		return tokenResponse{}, fmt.Errorf("workload: token response has token_type %q, want DPoP", token.TokenType)
	case token.ExpiresIn <= 0:
		return tokenResponse{}, errors.New("workload: token response has no positive expires_in")
	}

	return token, nil
}

// validTokenValue reports whether s can go in an Authorization header: visible
// ASCII only.
func validTokenValue(s string) bool {
	for i := range len(s) {
		if s[i] < 0x21 || s[i] > 0x7e {
			return false
		}
	}

	return true
}

func (i *Issuer) readAssertion() (string, error) {
	data, err := os.ReadFile(i.assertionFile)
	if err != nil {
		return "", fmt.Errorf("workload: read service account token: %w", err)
	}

	assertion := strings.TrimSpace(string(data))
	if assertion == "" {
		return "", fmt.Errorf("workload: service account token file %s is empty", i.assertionFile)
	}

	return assertion, nil
}
