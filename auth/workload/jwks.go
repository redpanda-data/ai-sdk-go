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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	// minJWKSRefresh is the shortest time between two attempts to fetch the
	// JWKS, also after a failed attempt. A token with an unknown kid starts
	// a fetch only after it, so self-made tokens cannot make the verifier
	// fetch on each request.
	minJWKSRefresh = 30 * time.Second
	// minJWKSRetry is the shorter time between two attempts while no fetch
	// has succeeded, so a short failure at startup does not refuse each
	// token for minJWKSRefresh.
	minJWKSRetry = 5 * time.Second
	// maxJWKSAge is the age after which the verifier fetches the JWKS again,
	// so a key that the issuer removed stops working.
	maxJWKSAge = 5 * time.Minute
	// jwksGrace is how long after maxJWKSAge the verifier keeps using its
	// last JWKS while the issuer does not answer, so a short outage of the
	// JWKS does not stop the agent. After it, the verifier refuses each
	// token (fail closed).
	jwksGrace = 30 * time.Minute
	// jwksTimeout bounds one fetch of the JWKS.
	jwksTimeout = 10 * time.Second
	// maxJWKSResponse bounds the body of the JWKS.
	maxJWKSResponse = 1 << 20
	// tokenLeeway is the clock difference accepted for exp and nbf, as at
	// the workspace issuer (identity.DefaultLeeway).
	tokenLeeway = 30 * time.Second
)

// ErrJWKSUnavailable is wrapped by the error of ProofVerifier.SubjectToken
// when the verifier has no usable JWKS of the issuer: no fetch succeeded,
// or the last one is older than its grace period. The token was not
// checked, so the caller can retry later; a server can answer 503.
var ErrJWKSUnavailable = errors.New("workload: the JWKS of the issuer is not available")

// jwks is the cached key set of an issuer. It is safe for concurrent use.
// One fetch runs at a time, outside the lock, and the requests that need
// it wait for it; the others keep using the cached keys.
type jwks struct {
	url    string
	client *http.Client
	now    func() time.Time

	mu        sync.Mutex
	keys      map[string]*ecdsa.PublicKey
	fetched   time.Time // the start of the last successful fetch
	attempted time.Time // the start of the last fetch
	inflight  chan struct{}
	lastErr   error
}

// key returns the ES256 key with the kid. It starts a fetch on first use,
// when the cache is older than maxJWKSAge, and for an unknown kid, but not
// more often than minJWKSRefresh (minJWKSRetry while no fetch succeeded). A
// known key of a fresh cache is returned at once. Else key waits for the
// running fetch, so a key that the issuer removed stops working at the
// refresh. If no fetch can run or the last fetch failed, key uses the cache
// while it is not older than maxJWKSAge plus jwksGrace, and then fails.
func (j *jwks) key(ctx context.Context, kid string) (*ecdsa.PublicKey, error) {
	key, wait, err := j.lookup(ctx, kid, false)
	if wait == nil {
		return key, err
	}

	select {
	case <-wait:
	case <-ctx.Done():
		return nil, fmt.Errorf("workload: wait for the JWKS: %w", ctx.Err())
	}

	key, _, err = j.lookup(ctx, kid, true)

	return key, err
}

// lookup returns the key, or the fetch to wait for, or an error. Unless
// final is true, it starts a fetch if the cache needs one and the throttle
// allows it, and returns a running fetch to wait for. With final, it does
// not start or wait for a fetch.
func (j *jwks) lookup(ctx context.Context, kid string, final bool) (*ecdsa.PublicKey, chan struct{}, error) {
	j.mu.Lock()
	defer j.mu.Unlock()

	now := j.now()
	key, known := j.keys[kid]
	age := now.Sub(j.fetched)
	fresh := !j.fetched.IsZero() && age < maxJWKSAge
	usable := !j.fetched.IsZero() && age < maxJWKSAge+jwksGrace

	if known && fresh {
		return key, nil, nil
	}

	if !final {
		interval := minJWKSRefresh
		if j.fetched.IsZero() {
			interval = minJWKSRetry
		}

		if j.inflight == nil && (j.attempted.IsZero() || now.Sub(j.attempted) >= interval) {
			j.attempted = now
			j.inflight = make(chan struct{})

			go j.refresh(context.WithoutCancel(ctx), now, j.inflight)
		}

		// A known key of a stale cache waits for the first refresh only.
		// After a refresh failed, the issuer can hang, so the key is used
		// at once while the retry runs.
		if j.inflight != nil && (!known || !usable || j.lastErr == nil) {
			return nil, j.inflight, nil
		}
	}

	switch {
	case known && usable:
		return key, nil, nil
	case !usable:
		cause := j.lastErr
		if cause == nil {
			cause = errors.New("no fetch succeeded")
		}

		return nil, nil, fmt.Errorf("%w: %w", ErrJWKSUnavailable, cause)
	default:
		return nil, nil, fmt.Errorf("workload: the JWKS of the issuer has no key %q", kid)
	}
}

// refresh fetches the JWKS that started at start, stores the result and
// closes done.
func (j *jwks) refresh(ctx context.Context, start time.Time, done chan struct{}) {
	keys, err := j.fetch(ctx)

	j.mu.Lock()
	defer j.mu.Unlock()

	if err == nil {
		j.keys, j.fetched = keys, start
	}

	j.lastErr = err
	j.inflight = nil

	close(done)
}

// fetch gets the JWKS and returns its ES256 signing keys by kid.
func (j *jwks) fetch(ctx context.Context) (map[string]*ecdsa.PublicKey, error) {
	ctx, cancel := context.WithTimeout(ctx, jwksTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, j.url, nil)
	if err != nil {
		return nil, fmt.Errorf("workload: JWKS request: %w", err)
	}

	req.Header.Set("Accept", "application/json")

	resp, err := j.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("workload: fetch the JWKS: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("workload: fetch the JWKS: HTTP %d", resp.StatusCode)
	}

	var set struct {
		Keys []struct {
			publicJWK

			Kid string `json:"kid"`
			Alg string `json:"alg"`
			Use string `json:"use"`
		} `json:"keys"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxJWKSResponse)).Decode(&set); err != nil {
		return nil, fmt.Errorf("workload: decode the JWKS: %w", err)
	}

	keys := make(map[string]*ecdsa.PublicKey, len(set.Keys))
	// A kid in the set two times is ambiguous, so the verifier uses neither.
	duplicate := map[string]bool{}

	for _, k := range set.Keys {
		if k.Kid == "" || k.Kty != ktyEC || k.Crv != crvP256 || (k.Alg != "" && k.Alg != algES256) || (k.Use != "" && k.Use != "sig") {
			continue
		}

		key, err := ecKey(k.publicJWK)
		if err != nil {
			continue
		}

		if _, ok := keys[k.Kid]; ok || duplicate[k.Kid] {
			delete(keys, k.Kid)
			duplicate[k.Kid] = true

			continue
		}

		keys[k.Kid] = key
	}

	return keys, nil
}

// ecKey returns the P-256 public key of jwk.
func ecKey(jwk publicJWK) (*ecdsa.PublicKey, error) {
	x, errX := base64.RawURLEncoding.DecodeString(jwk.X)
	y, errY := base64.RawURLEncoding.DecodeString(jwk.Y)

	if errX != nil || errY != nil || len(x) != 32 || len(y) != 32 {
		return nil, errors.New("workload: jwk has bad coordinates")
	}

	key, err := ecdsa.ParseUncompressedPublicKey(elliptic.P256(), append(append([]byte{4}, x...), y...))
	if err != nil {
		return nil, fmt.Errorf("workload: jwk: %w", err)
	}

	return key, nil
}

// verifyES256 checks the ES256 signature of the compact JWS parts.
func verifyES256(key *ecdsa.PublicKey, parts []string) error {
	signature, err := base64.RawURLEncoding.DecodeString(parts[2])
	if err != nil || len(signature) != 64 {
		return errors.New("signature is not ES256")
	}

	digest := sha256.Sum256([]byte(parts[0] + "." + parts[1]))
	if !ecdsa.Verify(key, digest[:], new(big.Int).SetBytes(signature[:32]), new(big.Int).SetBytes(signature[32:])) {
		return errors.New("signature does not verify")
	}

	return nil
}

// audience is the aud claim: one string or a list (RFC 7519 section 4.1.3).
type audience []string

func (a *audience) UnmarshalJSON(data []byte) error {
	var one string
	if err := json.Unmarshal(data, &one); err == nil {
		*a = audience{one}

		return nil
	}

	var many []string
	if err := json.Unmarshal(data, &many); err != nil {
		return errors.New("aud is not a string or a list of strings")
	}

	*a = many

	return nil
}

// verifiedClaims are the claims of a received token that the verifier checks.
type verifiedClaims struct {
	tokenClaims

	Iss string   `json:"iss"`
	Aud audience `json:"aud"`
	Exp *float64 `json:"exp"`
	Nbf *float64 `json:"nbf"`
}

// verifyToken checks the signature of token with the issuer's JWKS, and its
// iss, aud, exp and nbf claims. It returns the claims of a token that
// passes.
func (v *ProofVerifier) verifyToken(ctx context.Context, token string) (tokenClaims, error) {
	parts := strings.Split(token, ".")
	if len(parts) != 3 {
		return tokenClaims{}, errors.New("workload: token is not a JWT")
	}

	var header struct {
		Alg  string          `json:"alg"`
		Typ  string          `json:"typ"`
		Kid  string          `json:"kid"`
		Crit json.RawMessage `json:"crit"`
	}
	if err := decodeJSONSegment(parts[0], &header); err != nil {
		return tokenClaims{}, fmt.Errorf("workload: token header: %w", err)
	}

	switch {
	case header.Alg != algES256:
		return tokenClaims{}, fmt.Errorf("workload: token alg is %q, want ES256", header.Alg)
	case !strings.EqualFold(header.Typ, "at+jwt"):
		return tokenClaims{}, fmt.Errorf("workload: token typ is %q, want at+jwt", header.Typ)
	case header.Kid == "":
		return tokenClaims{}, errors.New("workload: token has no kid")
	case header.Crit != nil:
		return tokenClaims{}, errors.New("workload: token has critical header parameters")
	}

	key, err := v.keys.key(ctx, header.Kid)
	if err != nil {
		return tokenClaims{}, err
	}

	if err := verifyES256(key, parts); err != nil {
		return tokenClaims{}, fmt.Errorf("workload: token %w", err)
	}

	var claims verifiedClaims
	if err := decodeJSONSegment(parts[1], &claims); err != nil {
		return tokenClaims{}, fmt.Errorf("workload: token claims: %w", err)
	}

	now := v.now()

	switch {
	case claims.Iss != v.issuer:
		return tokenClaims{}, fmt.Errorf("workload: token iss is %q, want %q", claims.Iss, v.issuer)
	case !slices.Contains(claims.Aud, v.audience):
		return tokenClaims{}, fmt.Errorf("workload: token aud is %q, want %q", []string(claims.Aud), v.audience)
	case claims.Exp == nil:
		return tokenClaims{}, errors.New("workload: token has no exp")
	case !now.Before(unixTime(*claims.Exp).Add(tokenLeeway)):
		return tokenClaims{}, errors.New("workload: token expired")
	case claims.Nbf != nil && now.Add(tokenLeeway).Before(unixTime(*claims.Nbf)):
		return tokenClaims{}, errors.New("workload: token nbf is in the future")
	}

	return claims.tokenClaims, nil
}

// maxNumericDate bounds a NumericDate, far after any real token expiry, so
// the conversion to a time cannot overflow.
const maxNumericDate = 1e11

// unixTime converts a NumericDate (seconds, possibly fractional) to a time.
func unixTime(seconds float64) time.Time {
	seconds = min(max(seconds, 0), maxNumericDate)
	whole := math.Floor(seconds)

	return time.Unix(int64(whole), int64((seconds-whole)*float64(time.Second)))
}

// checkJWKSURL refuses a JWKS URL that is not absolute https, except plain
// http on a loopback host or, with inMesh, any host.
func checkJWKSURL(raw string, inMesh bool) error {
	u, err := url.Parse(raw)

	switch {
	case raw == "":
		return errors.New("workload: the verifier needs a JWKS URL")
	case err != nil:
		return fmt.Errorf("workload: JWKS URL: %w", err)
	case u.Host == "" || u.User != nil:
		return errors.New("workload: JWKS URL must be absolute, with no user information")
	case u.RawQuery != "" || u.ForceQuery || u.Fragment != "":
		return errors.New("workload: JWKS URL must not have a query or fragment")
	case u.Scheme == schemeHTTPS:
	case u.Scheme == schemeHTTP && (inMesh || isLoopback(u.Hostname())):
	default:
		return errors.New("workload: JWKS URL must use https, or http with InsecureInMesh")
	}

	return nil
}
