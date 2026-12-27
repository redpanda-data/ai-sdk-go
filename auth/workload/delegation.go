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
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

const (
	exchangeGrant = "urn:ietf:params:oauth:grant-type:token-exchange"
	accessTypeURN = "urn:ietf:params:oauth:token-type:access_token"
)

// SubjectToken returns the Bearer token that the workspace gateway sent to the
// agent in the Authorization header of req, for the user's call. Pass the
// result to OnBehalfOf. The agent does not need to verify the token: the issuer
// does at the exchange, and refuses a token that is not for this agent.
//
// SubjectToken refuses a DPoP token, and a Bearer token bound to a DPoP key
// (one with a cnf.jkt claim): an agent earlier in a chain sends its
// on-behalf-of token with DPoP, and ProofVerifier.SubjectToken must check its
// proof. SubjectToken does not check the token: do not act on the request
// before the exchange succeeds (Delegation.Scope). ProofVerifier.SubjectToken
// authenticates a Bearer token before the agent acts on it.
func SubjectToken(req *http.Request) (string, error) {
	scheme, token, err := authorization(req)
	if err != nil {
		return "", err
	}

	if !strings.EqualFold(scheme, "Bearer") {
		return "", errors.New("workload: request has a DPoP token; use ProofVerifier.SubjectToken to check its proof")
	}

	return bearerToken(token)
}

// authorization returns the scheme and the token of the Authorization header
// of req, for the Bearer or the DPoP scheme.
func authorization(req *http.Request) (string, string, error) {
	values := req.Header.Values("Authorization")
	if len(values) != 1 {
		return "", "", errors.New("workload: request has no single Authorization header")
	}

	scheme, token, ok := strings.Cut(values[0], " ")
	token = strings.TrimSpace(token)

	if !ok || token == "" || (!strings.EqualFold(scheme, "Bearer") && !strings.EqualFold(scheme, "DPoP")) || !validTokenValue(token) {
		return "", "", errors.New("workload: request has no Bearer or DPoP token")
	}

	return scheme, token, nil
}

// bearerToken refuses a Bearer token that is bound to a DPoP key: RFC 9449
// section 7.2 forbids accepting a bound token without its proof.
func bearerToken(token string) (string, error) {
	if claims, ok := unverifiedClaims(token); ok && claims.Confirmation.JKT != "" {
		return "", errors.New("workload: Bearer token is bound to a DPoP key and needs a DPoP proof")
	}

	return token, nil
}

// OnBehalfOf returns a transport that calls audience for the user of
// subjectToken: the token the agent received for this request (SubjectToken,
// or ProofVerifier.SubjectToken). It exchanges subjectToken at the token
// endpoint (RFC 8693, with the service account token as the client assertion
// and a DPoP proof) for an on-behalf-of token whose audience is the next hop,
// and sends each request with that token and a DPoP proof, like Transport.
//
// audience is the next hop: a service, or another agent of the workspace.
// scopes are the scopes to ask for. The issuer intersects them with the scope
// of subjectToken, the agent's permissions and the user's consent, so the new
// token never has more than subjectToken and can have less than asked for:
// Delegation.Scope returns what the issuer granted. With no scopes, the token
// has an empty scope.
//
// The transport exchanges on the first request (or the first Scope call) and
// keeps the token until shortly before it expires, then exchanges subjectToken
// again. It does not share tokens with other transports, because each subject
// token is for one user. A refusal comes back as a *TokenError, and a reply
// whose issued_token_type is not an access token is refused.
func (i *Issuer) OnBehalfOf(subjectToken, audience string, scopes []string, base http.RoundTripper) (*Delegation, error) {
	if subjectToken == "" || !validTokenValue(subjectToken) {
		return nil, errors.New("workload: subject token must not be empty")
	}

	if audience == "" {
		return nil, errors.New("workload: audience must not be empty")
	}

	if base == nil {
		base = http.DefaultTransport
	}

	d := &Delegation{entry: &cachedToken{lock: make(chan struct{}, 1)}}
	scope := strings.Join(scopes, " ")
	d.exchange = func(ctx context.Context) (*cachedToken, error) {
		return i.delegated(ctx, d.entry, subjectToken, audience, scope)
	}
	d.roundTrip = func(req *http.Request) (*http.Response, error) {
		return i.roundTrip(req, func(ctx context.Context) (string, error) {
			entry, err := d.exchange(ctx)
			if err != nil {
				return "", err
			}

			return entry.accessToken, nil
		}, base)
	}

	return d, nil
}

// Delegation is the http.RoundTripper of OnBehalfOf. Make one only with
// OnBehalfOf; the zero value is not usable.
type Delegation struct {
	entry     *cachedToken
	exchange  func(context.Context) (*cachedToken, error)
	roundTrip roundTripFunc
}

// RoundTrip sends req with the on-behalf-of token and a DPoP proof.
func (d *Delegation) RoundTrip(req *http.Request) (*http.Response, error) {
	return d.roundTrip(req)
}

// Scope returns the scopes the issuer granted to the current on-behalf-of
// token, exchanging subjectToken first if the transport has no current token.
// They can be fewer than the scopes asked for; none means an empty scope.
func (d *Delegation) Scope(ctx context.Context) ([]string, error) {
	entry, err := d.exchange(ctx)
	if err != nil {
		return nil, err
	}

	return entry.scope, nil
}

// delegated returns entry with a current token, exchanging subjectToken for a
// new one when needed. The caller must not change the returned values.
func (i *Issuer) delegated(ctx context.Context, entry *cachedToken, subjectToken, audience, scope string) (*cachedToken, error) {
	select {
	case entry.lock <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}

	defer func() { <-entry.lock }()

	requested := i.now()
	if entry.accessToken != "" && requested.Before(entry.refreshAt) {
		return entry.snapshot(), nil
	}

	assertion, err := i.readAssertion()
	if err != nil {
		return nil, err
	}

	form := url.Values{
		"grant_type":            {exchangeGrant},
		"subject_token":         {subjectToken},
		"subject_token_type":    {accessTypeURN},
		"requested_token_type":  {accessTypeURN},
		"client_assertion_type": {clientAssertionType},
		"client_assertion":      {assertion},
		"audience":              {audience},
	}
	if scope != "" {
		form.Set("scope", scope)
	}

	resp, err := i.send(ctx, form)
	if err != nil {
		return nil, err
	}

	if resp.IssuedTokenType != accessTypeURN {
		return nil, fmt.Errorf("workload: token exchange response has issued_token_type %q, want %s", resp.IssuedTokenType, accessTypeURN)
	}

	entry.set(requested, resp)

	return entry.snapshot(), nil
}
