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
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	testIssuerURL = "https://issuer.example.com"
	testAgentAud  = testIssuerURL + "/agents/agt_b"
)

// jwtSigner signs ES256 JWTs with one key and its kid.
type jwtSigner struct {
	key *ecdsa.PrivateKey
	kid string
	jwk publicJWK
}

func newJWTSigner(t *testing.T, kid string) *jwtSigner {
	t.Helper()

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)

	jwk, err := publicKeyJWK(&key.PublicKey)
	require.NoError(t, err)

	return &jwtSigner{key: key, kid: kid, jwk: jwk}
}

// accessClaims are the claims of an access token of the fakes.
type accessClaims struct {
	Iss string        `json:"iss,omitempty"`
	Sub string        `json:"sub,omitempty"`
	Aud string        `json:"aud,omitempty"`
	JTI string        `json:"jti,omitempty"`
	Exp int64         `json:"exp,omitempty"`
	Nbf int64         `json:"nbf,omitempty"`
	CNF *confirmation `json:"cnf,omitempty"`
	Act *actor        `json:"act,omitempty"`
	// AudList is aud as a list, in place of Aud.
	AudList []string `json:"-"`
}

type actor struct {
	Sub string `json:"sub"`
}

type confirmation struct {
	JKT string `json:"jkt"`
}

// sign returns the compact JWS of claims. It does not fail a test, so a
// handler of a fake can call it.
func (s *jwtSigner) sign(claims accessClaims) (string, error) {
	return s.signHeader(map[string]any{"alg": "ES256", "typ": "at+jwt", "kid": s.kid}, claims)
}

// signHeader is sign with the JOSE header.
func (s *jwtSigner) signHeader(head map[string]any, claims accessClaims) (string, error) {
	header, err := json.Marshal(head)
	if err != nil {
		return "", err
	}

	var payload []byte

	if claims.AudList != nil {
		type withList struct {
			accessClaims

			Aud []string `json:"aud"`
		}

		payload, err = json.Marshal(withList{accessClaims: claims, Aud: claims.AudList})
	} else {
		payload, err = json.Marshal(claims)
	}

	if err != nil {
		return "", err
	}

	input := base64.RawURLEncoding.EncodeToString(header) + "." + base64.RawURLEncoding.EncodeToString(payload)
	digest := sha256.Sum256([]byte(input))

	r, sig, err := ecdsa.Sign(rand.Reader, s.key, digest[:])
	if err != nil {
		return "", err
	}

	signature := make([]byte, 64)
	r.FillBytes(signature[:32])
	sig.FillBytes(signature[32:])

	return input + "." + base64.RawURLEncoding.EncodeToString(signature), nil
}

// jwksEntry is one key of the JWKS of a fake.
type jwksEntry struct {
	publicJWK

	Alg string `json:"alg"`
	Use string `json:"use"`
	Kid string `json:"kid"`
}

func (s *jwtSigner) entry() jwksEntry {
	return jwksEntry{publicJWK: s.jwk, Alg: "ES256", Use: "sig", Kid: s.kid}
}

// testIssuer is a JWKS endpoint and the signer of the tokens of an issuer.
type testIssuer struct {
	server *httptest.Server

	mu      sync.Mutex
	signers []*jwtSigner
	current *jwtSigner
	down    bool
	fetches int
	// extra holds more entries of the JWKS, and delay slows each fetch.
	extra    []any
	delay    time.Duration
	redirect bool
}

func newTestIssuer(t *testing.T) *testIssuer {
	t.Helper()

	iss := &testIssuer{}
	iss.current = newJWTSigner(t, "kid-1")
	iss.signers = []*jwtSigner{iss.current}
	iss.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		iss.mu.Lock()
		defer iss.mu.Unlock()

		iss.fetches++

		if iss.delay > 0 {
			iss.mu.Unlock()
			time.Sleep(iss.delay)
			iss.mu.Lock()
		}

		switch {
		case iss.down:
			http.Error(w, "down", http.StatusServiceUnavailable)

			return
		case iss.redirect:
			http.Redirect(w, r, "/elsewhere", http.StatusFound)

			return
		}

		keys := make([]any, 0, len(iss.signers)+len(iss.extra))
		for _, s := range iss.signers {
			keys = append(keys, s.entry())
		}

		keys = append(keys, iss.extra...)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"keys": keys})
	}))
	t.Cleanup(iss.server.Close)

	return iss
}

func (iss *testIssuer) jwksURL() string { return iss.server.URL + "/jwks" }

// rotate adds a new key with a new kid and signs with it from now on.
func (iss *testIssuer) rotate(t *testing.T, kid string) {
	t.Helper()

	s := newJWTSigner(t, kid)

	iss.mu.Lock()
	defer iss.mu.Unlock()

	iss.signers = append(iss.signers, s)
	iss.current = s
}

// removeOld keeps only the current key in the JWKS.
func (iss *testIssuer) removeOld() {
	iss.mu.Lock()
	defer iss.mu.Unlock()

	iss.signers = []*jwtSigner{iss.current}
}

func (iss *testIssuer) setDelay(d time.Duration) {
	iss.mu.Lock()
	defer iss.mu.Unlock()

	iss.delay = d
}

func (iss *testIssuer) setDown(down bool) {
	iss.mu.Lock()
	defer iss.mu.Unlock()

	iss.down = down
}

func (iss *testIssuer) fetchCount() int {
	iss.mu.Lock()
	defer iss.mu.Unlock()

	return iss.fetches
}

// token returns a token of the issuer for testAgentAud, bound to jkt when
// jkt is not empty, valid for five minutes.
func (iss *testIssuer) token(t *testing.T, jkt string) string {
	t.Helper()

	claims := accessClaims{Iss: testIssuerURL, Sub: "user", Aud: testAgentAud, JTI: randomID(t), Exp: time.Now().Add(5 * time.Minute).Unix()}
	if jkt != "" {
		claims.CNF = &confirmation{JKT: jkt}
	}

	return iss.signWith(t, claims)
}

func (iss *testIssuer) signWith(t *testing.T, claims accessClaims) string {
	t.Helper()

	iss.mu.Lock()
	s := iss.current
	iss.mu.Unlock()

	token, err := s.sign(claims)
	require.NoError(t, err)

	return token
}

// verifier returns a ProofVerifier for an agent at baseURL that trusts iss.
func (iss *testIssuer) verifier(t *testing.T, baseURL string) *ProofVerifier {
	t.Helper()

	v, err := NewProofVerifier(ProofVerifierConfig{BaseURL: baseURL, Issuer: testIssuerURL, Audience: testAgentAud, JWKSURL: iss.jwksURL()})
	require.NoError(t, err)

	return v
}

func randomID(t *testing.T) string {
	t.Helper()

	b := make([]byte, 12)
	_, err := rand.Read(b)
	require.NoError(t, err)

	return base64.RawURLEncoding.EncodeToString(b)
}

func TestProofVerifierRefusesASelfMadeToken(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	signer, jkt := testSigner(t)
	forger := newJWTSigner(t, "kid-1")

	// The same kid, iss and aud as a real token, but signed by another key.
	forged, err := forger.sign(accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix(), CNF: &confirmation{JKT: jkt}})
	require.NoError(t, err)

	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", forged, time.Now()))
	require.ErrorContains(t, err, "signature")
	assert.Empty(t, v.seen, "a token that does not verify must not reach the replay cache")

	// An unsigned token (the shape that a bound-token check reads).
	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", testJWT(t, "user", "", jkt), time.Now()))
	require.Error(t, err)
	assert.Empty(t, v.seen)
}

func TestProofVerifierChecksTheTokenClaims(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	signer, jkt := testSigner(t)
	now := time.Now()
	cnf := &confirmation{JKT: jkt}

	for _, tt := range []struct {
		name   string
		claims accessClaims
		want   string
	}{
		{name: "other issuer", claims: accessClaims{Iss: "https://other.example.com", Aud: testAgentAud, Exp: now.Add(time.Minute).Unix(), CNF: cnf}, want: "iss"},
		{name: "other audience", claims: accessClaims{Iss: testIssuerURL, Aud: testIssuerURL + "/agents/agt_c", Exp: now.Add(time.Minute).Unix(), CNF: cnf}, want: "aud"},
		{name: "no expiry", claims: accessClaims{Iss: testIssuerURL, Aud: testAgentAud, CNF: cnf}, want: "exp"},
		{name: "expired", claims: accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: now.Add(-tokenLeeway - time.Second).Unix(), CNF: cnf}, want: "expired"},
		{name: "not yet valid", claims: accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: now.Add(time.Hour).Unix(), Nbf: now.Add(tokenLeeway + time.Minute).Unix(), CNF: cnf}, want: "nbf"},
		{name: "expired inside the leeway", claims: accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: now.Add(-tokenLeeway / 2).Unix(), CNF: cnf}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			v := iss.verifier(t, agentBase)
			_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.signWith(t, tt.claims), now))

			if tt.want == "" {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, tt.want)
			assert.Empty(t, v.seen)
		})
	}
}

func TestProofVerifierFloodOfSelfMadeProofsDoesNotLockOutAnAgent(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	v.maxSeen, v.maxSeenPerCaller = 8, 8
	forger := newJWTSigner(t, "kid-1")

	// Three times the size of the cache, each with a new key.
	for range 3 * v.maxSeen {
		signer, jkt := testSigner(t)
		forged, err := forger.sign(accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix(), CNF: &confirmation{JKT: jkt}})
		require.NoError(t, err)

		_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", forged, time.Now()))
		require.Error(t, err)
	}

	assert.Empty(t, v.seen)

	signer, jkt := testSigner(t)
	_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), time.Now()))
	require.NoError(t, err)
}

func TestProofVerifierRefusesNewProofsWhenFull(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	v.maxSeen, v.maxSeenPerCaller = 4, 2

	call := func(signer *proofSigner, token string) error {
		_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, time.Now()))

		return err
	}

	a, jktA := testSigner(t)
	tokenA := iss.token(t, jktA)
	require.NoError(t, call(a, tokenA))
	require.NoError(t, call(a, tokenA))
	// One caller cannot take more than its share of the cache.
	err := call(a, tokenA)
	require.ErrorIs(t, err, ErrReplayCacheFull)
	require.ErrorContains(t, err, "of this caller")

	b, jktB := testSigner(t)
	tokenB := iss.token(t, jktB)
	require.NoError(t, call(b, tokenB))
	require.NoError(t, call(b, tokenB))

	// The cache is full: a new proof is refused, not an old one forgotten.
	c, jktC := testSigner(t)
	require.ErrorIs(t, call(c, iss.token(t, jktC)), ErrReplayCacheFull)
	assert.Len(t, v.seen, 4)
}

func TestProofVerifierFollowsAKeyRotation(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	now := time.Now()
	v.now = func() time.Time { return now }
	signer, jkt := testSigner(t)

	_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.NoError(t, err)
	require.Equal(t, 1, iss.fetchCount())

	// A token with the known kid needs no fetch.
	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.NoError(t, err)
	require.Equal(t, 1, iss.fetchCount())

	iss.rotate(t, "kid-2")

	// An unknown kid fetches the JWKS again, but not more often than
	// minJWKSRefresh.
	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.ErrorContains(t, err, "kid-2")
	require.Equal(t, 1, iss.fetchCount())

	now = now.Add(minJWKSRefresh)

	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.NoError(t, err)
	assert.Equal(t, 2, iss.fetchCount())
}

func TestProofVerifierFailsClosedWithNoJWKS(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	iss.setDown(true)

	v := iss.verifier(t, agentBase)
	signer, jkt := testSigner(t)

	_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), time.Now()))
	require.ErrorContains(t, err, "JWKS")
	assert.Empty(t, v.seen)

	// An unreachable JWKS host fails closed too.
	v, err = NewProofVerifier(ProofVerifierConfig{BaseURL: agentBase, Issuer: testIssuerURL, Audience: testAgentAud, JWKSURL: "http://127.0.0.1:1/jwks"})
	require.NoError(t, err)

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	req := agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), time.Now()).WithContext(ctx)

	_, err = v.SubjectToken(req)
	require.ErrorContains(t, err, "JWKS")
}

func TestProofVerifierVerifiesABearerToken(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	token := iss.token(t, "")

	req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, agentBase+"/run", nil)
	req.Header.Set("Authorization", "Bearer "+token)

	got, err := v.SubjectToken(req)
	require.NoError(t, err)
	assert.Equal(t, token, got)

	// A self-made Bearer token is refused.
	forged, err := newJWTSigner(t, "kid-1").sign(accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix()})
	require.NoError(t, err)
	req.Header.Set("Authorization", "Bearer "+forged)

	_, err = v.SubjectToken(req)
	require.ErrorContains(t, err, "signature")
}

func TestNewProofVerifierValidatesTheConfig(t *testing.T) {
	t.Parallel()

	good := ProofVerifierConfig{BaseURL: agentBase, Issuer: testIssuerURL, Audience: testAgentAud, JWKSURL: "https://issuer.example.com/jwks"}

	for _, tt := range []struct {
		name string
		edit func(*ProofVerifierConfig)
		want string
	}{
		{name: "no issuer", edit: func(c *ProofVerifierConfig) { c.Issuer = "" }, want: "issuer"},
		{name: "no audience", edit: func(c *ProofVerifierConfig) { c.Audience = "" }, want: "audience"},
		{name: "no JWKS URL", edit: func(c *ProofVerifierConfig) { c.JWKSURL = "" }, want: "JWKS URL"},
		{name: "plain-http JWKS URL", edit: func(c *ProofVerifierConfig) { c.JWKSURL = "http://issuer.example.com/jwks" }, want: "https"},
		{name: "JWKS URL with a query", edit: func(c *ProofVerifierConfig) { c.JWKSURL = "https://issuer.example.com/jwks?x=1" }, want: "query"},
	} {
		cfg := good
		tt.edit(&cfg)
		_, err := NewProofVerifier(cfg)
		require.ErrorContains(t, err, tt.want, tt.name)
	}

	for _, ok := range []string{"http://127.0.0.1:8080/jwks", "http://localhost/jwks"} {
		cfg := good
		cfg.JWKSURL = ok
		_, err := NewProofVerifier(cfg)
		require.NoError(t, err, ok)
	}

	cfg := good
	cfg.JWKSURL, cfg.InsecureInMesh = "http://aigw.canopy.svc.cluster.local:8082/workspaces/ws_1/.well-known/jwks.json", true
	_, err := NewProofVerifier(cfg)
	require.NoError(t, err)
}

func TestProofVerifierRefusesABadTokenHeader(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	signer, jkt := testSigner(t)
	claims := accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix(), CNF: &confirmation{JKT: jkt}}

	for _, tt := range []struct {
		name   string
		header map[string]any
		want   string
	}{
		{name: "alg none", header: map[string]any{"alg": "none", "typ": "at+jwt", "kid": "kid-1"}, want: "alg"},
		{name: "alg HS256", header: map[string]any{"alg": "HS256", "typ": "at+jwt", "kid": "kid-1"}, want: "alg"},
		{name: "other typ", header: map[string]any{"alg": "ES256", "typ": "consent+jwt", "kid": "kid-1"}, want: "typ"},
		{name: "no typ", header: map[string]any{"alg": "ES256", "kid": "kid-1"}, want: "typ"},
		{name: "no kid", header: map[string]any{"alg": "ES256", "typ": "at+jwt"}, want: "kid"},
		{name: "crit", header: map[string]any{"alg": "ES256", "typ": "at+jwt", "kid": "kid-1", "crit": []string{"x"}}, want: "critical"},
	} {
		token, err := iss.current.signHeader(tt.header, claims)
		require.NoError(t, err)

		v := iss.verifier(t, agentBase)
		_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, time.Now()))
		require.ErrorContains(t, err, tt.want, tt.name)
	}

	// No header problem makes the verifier fetch the JWKS.
	assert.Zero(t, iss.fetchCount())

	// The typ check ignores the case, as the issuer does.
	token, err := iss.current.signHeader(map[string]any{"alg": "ES256", "typ": "AT+JWT", "kid": "kid-1"}, claims)
	require.NoError(t, err)

	_, err = iss.verifier(t, agentBase).SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, time.Now()))
	require.NoError(t, err)
}

func TestProofVerifierAcceptsAnAudienceList(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	signer, jkt := testSigner(t)
	token := iss.signWith(t, accessClaims{
		Iss: testIssuerURL, AudList: []string{"https://other.example.com", testAgentAud},
		Exp: time.Now().Add(time.Minute).Unix(), CNF: &confirmation{JKT: jkt},
	})

	_, err := iss.verifier(t, agentBase).SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, time.Now()))
	require.NoError(t, err)
}

func TestJWKSKeepsOnlyES256SigningKeys(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	other := newJWTSigner(t, "kid-x")
	entry := func(change func(*jwksEntry)) jwksEntry {
		e := other.entry()
		change(&e)

		return e
	}
	twin := newJWTSigner(t, "kid-1")
	iss.extra = []any{
		entry(func(e *jwksEntry) { e.Kid = "rsa"; e.Kty = "RSA" }),
		entry(func(e *jwksEntry) { e.Kid = "p384"; e.Crv = "P-384" }),
		entry(func(e *jwksEntry) { e.Kid = "enc"; e.Use = "enc" }),
		entry(func(e *jwksEntry) { e.Kid = "es384"; e.Alg = "ES384" }),
		entry(func(e *jwksEntry) { e.Kid = "" }),
		// A second key with the kid of the current key.
		twin.entry(),
	}

	v := iss.verifier(t, agentBase)
	keys, err := v.keys.fetch(t.Context())
	require.NoError(t, err)
	assert.Empty(t, keys, "only the duplicate kid-1 was an ES256 signing key, and a duplicate kid is dropped")
}

func TestJWKSRefusesARedirect(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	iss.redirect = true

	_, err := iss.verifier(t, agentBase).keys.fetch(t.Context())
	require.ErrorContains(t, err, "redirect")
}

func TestJWKSThrottlesFailedFetches(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	iss.setDown(true)

	v := iss.verifier(t, agentBase)
	now := time.Now()
	v.now = func() time.Time { return now }
	signer, jkt := testSigner(t)

	for range 5 {
		_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
		require.ErrorIs(t, err, ErrJWKSUnavailable)
	}

	assert.Equal(t, 1, iss.fetchCount(), "a failed fetch must not start a new fetch before minJWKSRetry")

	// While no fetch succeeded, the retry comes after minJWKSRetry.
	iss.setDown(false)

	now = now.Add(minJWKSRetry)

	_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.NoError(t, err)
	assert.Equal(t, 2, iss.fetchCount())

	// After a success, an unknown kid waits for minJWKSRefresh.
	iss.rotate(t, "kid-2")

	now = now.Add(minJWKSRetry)

	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.ErrorContains(t, err, "kid-2")
	assert.Equal(t, 2, iss.fetchCount())
}

func TestJWKSRunsOneFetchForConcurrentRequests(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	iss.setDelay(200 * time.Millisecond)
	v := iss.verifier(t, agentBase)

	var wg sync.WaitGroup

	for range 10 {
		signer, jkt := testSigner(t)
		token := iss.token(t, jkt)

		wg.Go(func() {
			// require must not run off the test goroutine.
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, agentBase+"/run", nil)
			if err != nil {
				t.Error(err)

				return
			}

			proof, err := signer.proof(http.MethodPost, req.URL, time.Now(), "", token)
			if err != nil {
				t.Error(err)

				return
			}

			req.Header.Set("Authorization", "DPoP "+token)
			req.Header.Set("DPoP", proof)

			if _, err := v.SubjectToken(req); err != nil {
				t.Error(err)
			}
		})
	}

	wg.Wait()
	assert.Equal(t, 1, iss.fetchCount())
}

func TestJWKSKeepsTheLastKeysForTheGracePeriod(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	now := time.Now()
	v.now = func() time.Time { return now }
	signer, jkt := testSigner(t)
	call := func() error {
		_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))

		return err
	}

	require.NoError(t, call())

	// The JWKS is down after maxJWKSAge: the verifier keeps its keys.
	iss.setDown(true)

	now = now.Add(maxJWKSAge + time.Second)

	require.NoError(t, call())

	// After the grace period, it refuses each token (fail closed).
	now = now.Add(jwksGrace)

	err := call()
	require.ErrorIs(t, err, ErrJWKSUnavailable)
	// The proof of the first call left the cache after seenFor, and the
	// refused call added none.
	assert.Len(t, v.seen, 1)
}

func TestJWKSDropsARemovedKey(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	now := time.Now()
	v.now = func() time.Time { return now }
	signer, jkt := testSigner(t)
	old := iss.token(t, jkt)

	_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", old, now))
	require.NoError(t, err)

	iss.rotate(t, "kid-2")
	iss.removeOld()

	// After maxJWKSAge the verifier fetches the JWKS before it uses kid-1;
	// it waits for that fetch, which no longer has kid-1.
	now = now.Add(maxJWKSAge)

	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", old, now))
	require.ErrorContains(t, err, `no key "kid-1"`)
	assert.Equal(t, 2, iss.fetchCount())

	_, err = v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", iss.token(t, jkt), now))
	require.NoError(t, err)
}

func TestReplayShareIsPerCaller(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	v.maxSeen, v.maxSeenPerCaller = 10, 2

	// One agent with a new key for each exchange: the share is for the
	// agent (act.sub), not for each key.
	for i := range 3 {
		signer, jkt := testSigner(t)
		token := iss.signWith(t, accessClaims{
			Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix(),
			CNF: &confirmation{JKT: jkt}, Act: &actor{Sub: "agt_a"},
		})

		_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, time.Now()))
		if i < 2 {
			require.NoError(t, err)
		} else {
			require.ErrorIs(t, err, ErrReplayCacheFull)
		}
	}

	// A different agent still has its share.
	signer, jkt := testSigner(t)
	token := iss.signWith(t, accessClaims{
		Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix(),
		CNF: &confirmation{JKT: jkt}, Act: &actor{Sub: "agt_b"},
	})

	_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, time.Now()))
	require.NoError(t, err)
}

// TestJWKSServesKnownKeysDuringAFetch starts a slow fetch with a token with
// an unknown kid. A token with a known kid of a fresh cache does not wait
// for it. After a failed refresh of a stale cache, a known kid does not
// wait for the retry either.
func TestJWKSServesKnownKeysDuringAFetch(t *testing.T) {
	t.Parallel()

	iss := newTestIssuer(t)
	v := iss.verifier(t, agentBase)
	now := time.Now()

	var clock sync.Mutex

	v.now = func() time.Time {
		clock.Lock()
		defer clock.Unlock()

		return now
	}
	advance := func(d time.Duration) {
		clock.Lock()
		defer clock.Unlock()

		now = now.Add(d)
	}
	signer, jkt := testSigner(t)
	// token returns a token that is valid at the clock of the verifier.
	token := func() string {
		return iss.signWith(t, accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: v.now().Add(5 * time.Minute).Unix(), CNF: &confirmation{JKT: jkt}})
	}
	call := func(token string) (time.Duration, error) {
		start := time.Now()
		_, err := v.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, v.now()))

		return time.Since(start), err
	}

	_, err := call(token())
	require.NoError(t, err)

	const slow = 2 * time.Second

	iss.setDelay(slow)

	// A token with an unknown kid after minJWKSRefresh starts a slow fetch.
	advance(minJWKSRefresh)

	forged, err := newJWTSigner(t, "kid-unknown").sign(accessClaims{Iss: testIssuerURL, Aud: testAgentAud, Exp: time.Now().Add(time.Minute).Unix()})
	require.NoError(t, err)

	done := make(chan struct{})

	go func() {
		defer close(done)

		_, _ = call(forged)
	}()

	require.Eventually(t, func() bool { return iss.fetchCount() == 2 }, time.Second, 5*time.Millisecond)

	took, err := call(token())
	require.NoError(t, err)
	assert.Less(t, took, slow/2, "a known kid of a fresh cache must not wait for the fetch")
	<-done

	// The cache gets stale, and a refresh fails. Then the issuer hangs.
	iss.setDelay(0)
	iss.setDown(true)
	advance(maxJWKSAge)

	_, err = call(token())
	require.NoError(t, err, "the first refresh fails, so the stale cache is used")

	iss.setDelay(slow)
	advance(minJWKSRefresh)

	took, err = call(token())
	require.NoError(t, err)
	assert.Less(t, took, slow/2, "after a failed refresh, a known kid must not wait for the retry")
}
