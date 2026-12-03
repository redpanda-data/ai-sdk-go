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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"
)

const (
	// The iat window of a received proof: from proofMaxAge plus proofLeeway
	// before now to proofLeeway after now, as at the workspace gateway.
	proofMaxAge = 10 * time.Second
	proofLeeway = 5 * time.Second
	// maxSeenProofs bounds the replay cache. When it is full the verifier
	// forgets its oldest proof, so a flood of proofs cannot lock callers out.
	maxSeenProofs = 10000
	// seenFor is how long the replay cache keeps a proof: longer than any
	// accepted proof stays inside the iat window.
	seenFor = proofMaxAge + 2*proofLeeway + time.Second
	// maxProofJTI bounds the jti of a received proof.
	maxProofJTI = 256
)

// ProofVerifier checks the DPoP proof (RFC 9449 section 4.3) of a token that an
// agent receives from another agent, before the receiving agent exchanges the
// token with OnBehalfOf. The issuer checks the token's signature and audience
// at the exchange, but it never sees the request that carried the token, so
// only the receiving agent can check that the caller holds the token's key.
//
// The verifier does not check the token's signature: the token is not
// authenticated until the issuer accepts it at the exchange. Call
// Delegation.Scope before the agent acts on the request, so a forged token
// fails first. The replay cache is in memory and per verifier, so replicas
// behind one URL do not share it, and a flood of more than 10000 proofs in
// 21 seconds makes it forget the oldest ones; limit the rate of callers before
// the verifier. A ProofVerifier is safe for concurrent use.
type ProofVerifier struct {
	base *url.URL
	now  func() time.Time

	mu sync.Mutex
	// seen maps the key thumbprint and jti of each accepted proof to when
	// the cache may forget it, to refuse a replayed proof. order holds the
	// same keys oldest first; every entry lives for seenFor, so it is also
	// the order of expiry.
	seen  map[string]time.Time
	order []string
}

// NewProofVerifier returns a verifier for an agent that callers reach at
// baseURL (scheme, host and an optional path prefix, as the callers see it).
// The htu claim of each proof must be baseURL followed by the request's path.
func NewProofVerifier(baseURL string) (*ProofVerifier, error) {
	base, err := url.Parse(baseURL)

	switch {
	case err != nil:
		return nil, fmt.Errorf("workload: base URL: %w", err)
	case base.Scheme != "http" && base.Scheme != "https":
		return nil, errors.New("workload: base URL must use http or https")
	case base.Host == "" || base.User != nil:
		return nil, errors.New("workload: base URL must be absolute, with no user information")
	case base.RawQuery != "" || base.ForceQuery || base.Fragment != "":
		return nil, errors.New("workload: base URL must not have a query or fragment")
	}

	return &ProofVerifier{base: base, now: time.Now, seen: make(map[string]time.Time)}, nil
}

// SubjectToken returns the token in the Authorization header of req, for
// OnBehalfOf. A Bearer token from the workspace gateway is accepted as
// SubjectToken accepts it. A DPoP token from another agent must come with one
// DPoP proof that is signed with the key of the token's cnf.jkt claim, has
// the request's method and URL (htm, htu), a current iat, the hash of the
// token (ath), and a jti this verifier has not accepted before.
//
// The verifier reads cnf.jkt without checking the token's signature; the
// issuer checks the signature at the exchange, so a changed claim fails
// there. Pass the request as the server received it: the htu check uses its
// RequestURI, so a handler that rewrites the path does not change it.
func (v *ProofVerifier) SubjectToken(req *http.Request) (string, error) {
	scheme, token, err := authorization(req)
	if err != nil {
		return "", err
	}

	if strings.EqualFold(scheme, "Bearer") {
		return bearerToken(token)
	}

	claims, ok := unverifiedClaims(token)
	if !ok || claims.Confirmation.JKT == "" {
		return "", errors.New("workload: DPoP token has no cnf.jkt claim")
	}

	proofs := req.Header.Values("DPoP")
	if len(proofs) != 1 {
		return "", fmt.Errorf("workload: request has %d DPoP proofs, want 1", len(proofs))
	}

	proof, jkt, err := parseProof(proofs[0])
	if err != nil {
		return "", err
	}

	if subtle.ConstantTimeCompare([]byte(jkt), []byte(claims.Confirmation.JKT)) != 1 {
		return "", errors.New("workload: DPoP proof key is not the key of the token")
	}

	if err := v.checkClaims(req, proof, token); err != nil {
		return "", err
	}

	if err := v.remember(jkt, proof.JTI); err != nil {
		return "", err
	}

	return token, nil
}

// checkClaims checks the htm, htu, iat and ath claims of a received proof.
func (v *ProofVerifier) checkClaims(req *http.Request, proof proofClaims, token string) error {
	method := req.Method
	if method == "" {
		method = http.MethodGet
	}

	path := req.URL.EscapedPath()

	if req.RequestURI != "" {
		target, err := url.ParseRequestURI(req.RequestURI)
		if err != nil {
			return fmt.Errorf("workload: request target: %w", err)
		}

		path = target.EscapedPath()
	}

	htu := strings.TrimRight(v.base.String(), "/") + path
	now := v.now()
	iat := time.Unix(proof.IAT, 0)

	switch {
	case proof.JTI == "" || len(proof.JTI) > maxProofJTI:
		return errors.New("workload: DPoP proof jti is empty or too long")
	case proof.HTM != method:
		return fmt.Errorf("workload: DPoP proof htm is %q, want %q", proof.HTM, method)
	case !sameHTU(proof.HTU, htu):
		return fmt.Errorf("workload: DPoP proof htu is %q, want %q", proof.HTU, htu)
	case iat.Before(now.Add(-proofMaxAge-proofLeeway)) || iat.After(now.Add(proofLeeway)):
		return errors.New("workload: DPoP proof iat is not current")
	case subtle.ConstantTimeCompare([]byte(proof.ATH), []byte(accessTokenHash(token))) != 1:
		return errors.New("workload: DPoP proof ath is not the hash of the token")
	}

	return nil
}

// remember records an accepted proof, or refuses a replayed one.
func (v *ProofVerifier) remember(jkt, jti string) error {
	now := v.now()
	// A thumbprint is base64url, so it has no "." and the key is unique.
	id := jkt + "." + jti

	v.mu.Lock()
	defer v.mu.Unlock()

	for len(v.order) > 0 && (len(v.order) >= maxSeenProofs || now.After(v.seen[v.order[0]])) {
		delete(v.seen, v.order[0])
		v.order = v.order[1:]
	}

	if _, ok := v.seen[id]; ok {
		return errors.New("workload: DPoP proof was already used")
	}

	v.seen[id] = now.Add(seenFor)
	v.order = append(v.order, id)

	return nil
}

// parseProof verifies the signature of a compact DPoP proof with the key in
// its jwk header, and returns its claims and the RFC 7638 thumbprint of the
// key.
func parseProof(proof string) (proofClaims, string, error) {
	parts := strings.Split(proof, ".")
	if len(parts) != 3 {
		return proofClaims{}, "", errors.New("workload: DPoP proof is not a compact JWS")
	}

	var header struct {
		Typ  string          `json:"typ"`
		Alg  string          `json:"alg"`
		Crit json.RawMessage `json:"crit"`
		JWK  struct {
			publicJWK

			D string `json:"d"`
		} `json:"jwk"`
	}
	if err := decodeJSONSegment(parts[0], &header); err != nil {
		return proofClaims{}, "", fmt.Errorf("workload: DPoP proof header: %w", err)
	}

	switch {
	case !strings.EqualFold(header.Typ, "dpop+jwt") || header.Alg != "ES256" || header.JWK.Kty != "EC" || header.JWK.Crv != "P-256":
		return proofClaims{}, "", errors.New("workload: DPoP proof must be an ES256 dpop+jwt with a P-256 jwk")
	case header.JWK.D != "":
		return proofClaims{}, "", errors.New("workload: DPoP proof jwk is a private key")
	case header.Crit != nil:
		return proofClaims{}, "", errors.New("workload: DPoP proof has critical header parameters")
	}

	x, errX := base64.RawURLEncoding.DecodeString(header.JWK.X)
	y, errY := base64.RawURLEncoding.DecodeString(header.JWK.Y)

	if errX != nil || errY != nil || len(x) != 32 || len(y) != 32 {
		return proofClaims{}, "", errors.New("workload: DPoP proof jwk has bad coordinates")
	}

	key, err := ecdsa.ParseUncompressedPublicKey(elliptic.P256(), append(append([]byte{4}, x...), y...))
	if err != nil {
		return proofClaims{}, "", fmt.Errorf("workload: DPoP proof jwk: %w", err)
	}

	signature, err := base64.RawURLEncoding.DecodeString(parts[2])
	if err != nil || len(signature) != 64 {
		return proofClaims{}, "", errors.New("workload: DPoP proof signature is not ES256")
	}

	digest := sha256.Sum256([]byte(parts[0] + "." + parts[1]))
	if !ecdsa.Verify(key, digest[:], new(big.Int).SetBytes(signature[:32]), new(big.Int).SetBytes(signature[32:])) {
		return proofClaims{}, "", errors.New("workload: DPoP proof signature does not verify")
	}

	var claims proofClaims
	if err := decodeJSONSegment(parts[1], &claims); err != nil {
		return proofClaims{}, "", fmt.Errorf("workload: DPoP proof claims: %w", err)
	}

	thumbprint, err := jwkThumbprint(header.JWK.publicJWK)
	if err != nil {
		return proofClaims{}, "", err
	}

	return claims, thumbprint, nil
}

// jwkThumbprint is the RFC 7638 thumbprint of an EC public key.
func jwkThumbprint(jwk publicJWK) (string, error) {
	// publicJWK's members are in the lexicographic order RFC 7638 requires.
	data, err := json.Marshal(jwk)
	if err != nil {
		return "", fmt.Errorf("workload: DPoP jwk thumbprint: %w", err)
	}

	sum := sha256.Sum256(data)

	return base64.RawURLEncoding.EncodeToString(sum[:]), nil
}

// tokenClaims are the claims of an access token that the receiving side reads.
type tokenClaims struct {
	Confirmation struct {
		JKT string `json:"jkt"`
	} `json:"cnf"`
}

// unverifiedClaims decodes the payload of a JWT without checking its
// signature. It returns false if token is not a JWT.
func unverifiedClaims(token string) (tokenClaims, bool) {
	parts := strings.Split(token, ".")
	if len(parts) != 3 {
		return tokenClaims{}, false
	}

	var claims tokenClaims
	if decodeJSONSegment(parts[1], &claims) != nil {
		return tokenClaims{}, false
	}

	return claims, true
}

func decodeJSONSegment(segment string, v any) error {
	data, err := base64.RawURLEncoding.DecodeString(segment)
	if err != nil {
		return err
	}

	return json.Unmarshal(data, v)
}

// defaultPorts is the default port of each URL scheme sameHTU knows.
var defaultPorts = map[string]string{"http": "80", "https": "443"}

// sameHTU compares an htu claim with a request URL. It ignores the query and
// fragment (RFC 9449 section 4.3), the case of the scheme and host, and a
// default port, as the workspace issuer does.
func sameHTU(claim, want string) bool {
	normalize := func(raw string) (string, bool) {
		u, err := url.Parse(raw)
		if err != nil || u.Scheme == "" || u.Host == "" {
			return "", false
		}

		scheme, port := strings.ToLower(u.Scheme), u.Port()
		if port == "" {
			port = defaultPorts[scheme]
		}

		// An empty path is "/" (RFC 3986 section 6.2.3).
		path := u.EscapedPath()
		if path == "" {
			path = "/"
		}

		return scheme + "://" + strings.ToLower(u.Hostname()) + ":" + port + path, true
	}

	a, okA := normalize(claim)
	b, okB := normalize(want)

	return okA && okB && a == b
}
