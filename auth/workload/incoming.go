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
	// maxSeenProofs bounds the replay cache. Only proofs of tokens that
	// verify against the issuer's JWKS reach it, and it keeps each one for
	// seenFor (21s, the 20s iat window plus 1s). Thus 10000 proofs is about
	// 475 accepted calls a second for one verifier. When it is full, the
	// verifier refuses new proofs (fail closed) and keeps the old ones, so a
	// replay is never accepted.
	maxSeenProofs = 10000
	// maxSeenProofsPerCaller bounds the share of the cache of one caller
	// (tokenClaims.caller), about 47 calls a second, so one agent with valid
	// tokens cannot fill the cache for the others.
	maxSeenProofsPerCaller = 1000
	// seenFor is how long the replay cache keeps a proof: longer than any
	// accepted proof stays inside the iat window.
	seenFor = proofMaxAge + 2*proofLeeway + time.Second
	// maxProofJTI bounds the jti of a received proof.
	maxProofJTI = 256
)

// ProofVerifier authenticates a token that an agent receives, before the
// agent exchanges it with OnBehalfOf. It checks the token's signature with
// the issuer's JWKS, and its iss, aud, exp and nbf. For a DPoP token from
// another agent, it then checks the DPoP proof (RFC 9449 section 4.3): the
// issuer checks the token again at the exchange, but it never sees the
// request that carried the token, so only the receiving agent can check
// that the caller holds the token's key.
//
// The verifier does not see the revocations of the issuer or the policy of
// the agent: the exchange (OnBehalfOf) checks them. Thus a revoked token
// passes here until it expires, a maximum of 5 minutes for the workspace
// issuer.
//
// The replay cache is in memory and per verifier, so replicas behind one URL
// do not share it. Only proofs of verified tokens reach it. It accepts about
// 475 DPoP calls a second for one verifier, and about 47 for one caller
// (the current actor of the token, or its key). After that it refuses new
// proofs with an error that wraps ErrReplayCacheFull; retry later. The
// JWKS rules are those of jwks: a fetch at most each 30s, a refresh after 5
// minutes, and the last JWKS for 30 more minutes while the issuer does not
// answer. A ProofVerifier is safe for concurrent use.
type ProofVerifier struct {
	base     *url.URL
	issuer   string
	audience string
	keys     *jwks
	now      func() time.Time

	// maxSeen and maxSeenPerCaller are maxSeenProofs and
	// maxSeenProofsPerCaller; tests make them smaller.
	maxSeen, maxSeenPerCaller int

	mu sync.Mutex
	// seen maps the key thumbprint and jti of each accepted proof to when
	// the cache may forget it, to refuse a replayed proof. order holds the
	// same entries oldest first; every entry lives for seenFor, so it is
	// also the order of expiry. perCaller counts the entries of each
	// caller.
	seen      map[string]time.Time
	order     []seenProof
	perCaller map[string]int
}

type seenProof struct {
	id, caller string
}

// ErrReplayCacheFull is wrapped by the error of ProofVerifier.SubjectToken
// when the replay cache has no room for the proof of a valid token: the
// cache is full, or the caller has its whole share. The caller can retry
// later; a server can answer 429.
var ErrReplayCacheFull = errors.New("workload: the DPoP replay cache is full")

// ProofVerifierConfig holds the settings of a ProofVerifier.
type ProofVerifierConfig struct {
	// BaseURL is the URL of the agent as its callers see it: scheme, host
	// and an optional path prefix. The htu claim of each proof must be
	// BaseURL followed by the request's path.
	BaseURL string
	// Issuer is the iss claim of the tokens, the workspace issuer URL.
	Issuer string
	// Audience is the aud claim that a token for this agent has.
	Audience string
	// JWKSURL is the URL of the issuer's JWKS. It must use https, except on
	// a loopback host or with InsecureInMesh.
	JWKSURL string
	// InsecureInMesh allows a plain-http JWKSURL on any host, for a pod
	// inside an Istio ambient mesh (WithInsecureInMesh).
	InsecureInMesh bool
	// HTTPClient fetches the JWKS. The verifier copies it and refuses
	// redirects. If it is nil, the verifier uses a new http.Client.
	HTTPClient *http.Client
}

// NewProofVerifier returns a verifier for cfg. It makes no request: it
// fetches the JWKS when it first verifies a token.
func NewProofVerifier(cfg ProofVerifierConfig) (*ProofVerifier, error) {
	base, err := url.Parse(cfg.BaseURL)

	switch {
	case err != nil:
		return nil, fmt.Errorf("workload: base URL: %w", err)
	case base.Scheme != schemeHTTP && base.Scheme != schemeHTTPS:
		return nil, errors.New("workload: base URL must use http or https")
	case base.Host == "" || base.User != nil:
		return nil, errors.New("workload: base URL must be absolute, with no user information")
	case base.RawQuery != "" || base.ForceQuery || base.Fragment != "":
		return nil, errors.New("workload: base URL must not have a query or fragment")
	case cfg.Issuer == "":
		return nil, errors.New("workload: the verifier needs the issuer")
	case cfg.Audience == "":
		return nil, errors.New("workload: the verifier needs the audience of the agent")
	}

	if err := checkJWKSURL(cfg.JWKSURL, cfg.InsecureInMesh); err != nil {
		return nil, err
	}

	client := &http.Client{}
	if cfg.HTTPClient != nil {
		*client = *cfg.HTTPClient
	}

	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return errors.New("workload: JWKS redirect refused")
	}

	v := &ProofVerifier{
		base: base, issuer: cfg.Issuer, audience: cfg.Audience, now: time.Now,
		maxSeen: maxSeenProofs, maxSeenPerCaller: maxSeenProofsPerCaller,
		seen: make(map[string]time.Time), perCaller: make(map[string]int),
	}
	v.keys = &jwks{url: cfg.JWKSURL, client: client, now: func() time.Time { return v.now() }}

	return v, nil
}

// SubjectToken returns the token in the Authorization header of req, for
// OnBehalfOf, after it verifies the token (verifyToken). A token that does
// not verify is refused before the verifier reads the proof. A Bearer token
// from the workspace gateway must not be bound (cnf.jkt). A DPoP token from
// another agent must come with one DPoP proof that is signed with the key
// of the token's cnf.jkt claim, has the request's method and URL (htm,
// htu), a current iat, the hash of the token (ath), and a jti this verifier
// has not accepted before.
//
// Pass the request as the server received it: the htu check uses its
// RequestURI, so a handler that rewrites the path does not change it. The
// JWKS fetch uses the context of req.
func (v *ProofVerifier) SubjectToken(req *http.Request) (string, error) {
	scheme, token, err := authorization(req)
	if err != nil {
		return "", err
	}

	claims, err := v.verifyToken(req.Context(), token)
	if err != nil {
		return "", err
	}

	if strings.EqualFold(scheme, "Bearer") {
		if claims.Confirmation.JKT != "" {
			return "", errors.New("workload: Bearer token is bound to a DPoP key and needs a DPoP proof")
		}

		return token, nil
	}

	if claims.Confirmation.JKT == "" {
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

	if err := v.remember(claims.caller(), jkt, proof.JTI); err != nil {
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

// remember records an accepted proof of the caller, or refuses a replayed
// one. It refuses a new proof when the cache is full or the caller has its
// whole share.
func (v *ProofVerifier) remember(caller, jkt, jti string) error {
	now := v.now()
	// A thumbprint is base64url, so it has no "." and the key is unique.
	id := jkt + "." + jti

	v.mu.Lock()
	defer v.mu.Unlock()

	for len(v.order) > 0 && now.After(v.seen[v.order[0].id]) {
		old := v.order[0]
		delete(v.seen, old.id)

		if v.perCaller[old.caller]--; v.perCaller[old.caller] <= 0 {
			delete(v.perCaller, old.caller)
		}

		v.order = v.order[1:]
	}

	switch _, used := v.seen[id]; {
	case used:
		return errors.New("workload: DPoP proof was already used")
	case v.perCaller[caller] >= v.maxSeenPerCaller:
		return fmt.Errorf("%w: too many recent DPoP proofs of this caller; retry later", ErrReplayCacheFull)
	case len(v.seen) >= v.maxSeen:
		return fmt.Errorf("%w; retry later", ErrReplayCacheFull)
	}

	v.seen[id] = now.Add(seenFor)
	v.perCaller[caller]++
	v.order = append(v.order, seenProof{id: id, caller: caller})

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
	case !strings.EqualFold(header.Typ, "dpop+jwt") || header.Alg != algES256 || header.JWK.Kty != ktyEC || header.JWK.Crv != crvP256:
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
	Sub          string `json:"sub"`
	Confirmation struct {
		JKT string `json:"jkt"`
	} `json:"cnf"`
	// Act is the current actor of an on-behalf-of token (RFC 8693 section
	// 4.1): the agent that sends it.
	Act *struct {
		Sub string `json:"sub"`
	} `json:"act"`
}

// caller returns the key of the share of the replay cache of the caller
// that sent a token: its current actor, or its DPoP key for a token with
// no actor. The issuer gives a token a new key at each exchange, so a key
// alone would let one agent take many shares.
func (c tokenClaims) caller() string {
	if c.Act != nil && c.Act.Sub != "" {
		return "act:" + c.Act.Sub
	}

	return "jkt:" + c.Confirmation.JKT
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
var defaultPorts = map[string]string{schemeHTTP: "80", schemeHTTPS: "443"}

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
