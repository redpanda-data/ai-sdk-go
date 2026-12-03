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
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const agentBase = "http://agent-b.agents.svc.cluster.local:8080"

// testSigner returns a proof signer with a new key, and the key's thumbprint.
func testSigner(t *testing.T) (*proofSigner, string) {
	t.Helper()

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)

	signer, err := newProofSigner(key)
	require.NoError(t, err)

	jwk, err := publicKeyJWK(&key.PublicKey)
	require.NoError(t, err)

	jkt, err := jwkThumbprint(jwk)
	require.NoError(t, err)

	return signer, jkt
}

// agentRequest returns a POST to agentBase+path with a DPoP token and a proof
// that signer signs for POST, htu and token at iat.
func agentRequest(t *testing.T, signer *proofSigner, path, htu, token string, iat time.Time) *http.Request {
	t.Helper()

	const method = http.MethodPost

	req := httptest.NewRequestWithContext(t.Context(), method, agentBase+path, nil)
	req.Header.Set("Authorization", "DPoP "+token)

	target, err := url.Parse(htu)
	require.NoError(t, err)

	proof, err := signer.proof(method, target, iat, "", token)
	require.NoError(t, err)
	req.Header.Set("DPoP", proof)

	return req
}

func TestProofVerifierAcceptsAProofOfTheTokenKey(t *testing.T) {
	t.Parallel()

	signer, jkt := testSigner(t)
	token := testJWT(t, "user", "", jkt)

	verifier, err := NewProofVerifier(agentBase)
	require.NoError(t, err)

	// The htu ignores the query and a default-port or case difference.
	req := agentRequest(t, signer, "/run?x=1", "HTTP://Agent-B.agents.svc.cluster.local:8080/run", token, time.Now())

	got, err := verifier.SubjectToken(req)
	require.NoError(t, err)
	assert.Equal(t, token, got)

	// The same proof again is a replay.
	_, err = verifier.SubjectToken(req)
	require.ErrorContains(t, err, "already used")
}

func TestProofVerifierRefusesABadProof(t *testing.T) {
	t.Parallel()

	signer, jkt := testSigner(t)
	other, _ := testSigner(t)
	token := testJWT(t, "user", "", jkt)
	now := time.Now()
	htu := agentBase + "/run"

	tests := []struct {
		name string
		req  func() *http.Request
		want string
	}{
		{
			name: "proof of another key",
			req:  func() *http.Request { return agentRequest(t, other, "/run", htu, token, now) },
			want: "not the key of the token",
		},
		{
			name: "other method",
			req: func() *http.Request {
				req := agentRequest(t, signer, "/run", htu, token, now)
				req.Method = http.MethodGet

				return req
			},
			want: "htm",
		},
		{
			name: "other path",
			req: func() *http.Request {
				return agentRequest(t, signer, "/run", agentBase+"/admin", token, now)
			},
			want: "htu",
		},
		{
			name: "other host",
			req: func() *http.Request {
				return agentRequest(t, signer, "/run", "http://agent-c.agents.svc.cluster.local:8080/run", token, now)
			},
			want: "htu",
		},
		{
			name: "old proof",
			req: func() *http.Request {
				return agentRequest(t, signer, "/run", htu, token, now.Add(-proofMaxAge-proofLeeway-2*time.Second))
			},
			want: "iat",
		},
		{
			name: "future proof",
			req: func() *http.Request {
				return agentRequest(t, signer, "/run", htu, token, now.Add(proofLeeway+2*time.Second))
			},
			want: "iat",
		},
		{
			name: "proof for another token",
			req: func() *http.Request {
				req := agentRequest(t, signer, "/run", htu, testJWT(t, "", "2", jkt), now)
				req.Header.Set("Authorization", "DPoP "+token)

				return req
			},
			want: "ath",
		},
		{
			name: "changed claims",
			req: func() *http.Request {
				req := agentRequest(t, signer, "/run", htu, token, now)
				proof := req.Header.Get("DPoP")
				parts := strings.Split(proof, ".")
				parts[1] = strings.Replace(parts[1], parts[1][:4], "AAAA", 1)
				req.Header.Set("DPoP", strings.Join(parts, "."))

				return req
			},
			want: "signature does not verify",
		},
		{
			name: "no proof",
			req: func() *http.Request {
				req := agentRequest(t, signer, "/run", htu, token, now)
				req.Header.Del("DPoP")

				return req
			},
			want: "0 DPoP proofs",
		},
		{
			name: "two proofs",
			req: func() *http.Request {
				req := agentRequest(t, signer, "/run", htu, token, now)
				req.Header.Add("DPoP", req.Header.Get("DPoP"))

				return req
			},
			want: "2 DPoP proofs",
		},
		{
			name: "token with no key",
			req: func() *http.Request {
				return agentRequest(t, signer, "/run", htu, testJWT(t, "user", "", ""), now)
			},
			want: "cnf.jkt",
		},
		{
			name: "token that is not a JWT",
			req:  func() *http.Request { return agentRequest(t, signer, "/run", htu, "opaque", now) },
			want: "cnf.jkt",
		},
		{
			name: "bound token as Bearer",
			req: func() *http.Request {
				req := agentRequest(t, signer, "/run", htu, token, now)
				req.Header.Set("Authorization", "Bearer "+token)

				return req
			},
			want: "needs a DPoP proof",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			verifier, err := NewProofVerifier(agentBase)
			require.NoError(t, err)

			_, err = verifier.SubjectToken(tt.req())
			require.ErrorContains(t, err, tt.want)
		})
	}
}

func TestProofVerifierAcceptsAnUnboundBearerToken(t *testing.T) {
	t.Parallel()

	verifier, err := NewProofVerifier(agentBase)
	require.NoError(t, err)

	token := testJWT(t, "user", "", "")
	req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, agentBase+"/run", nil)
	req.Header.Set("Authorization", "Bearer "+token)

	got, err := verifier.SubjectToken(req)
	require.NoError(t, err)
	assert.Equal(t, token, got)
}

func TestProofVerifierBoundsItsReplayCache(t *testing.T) {
	t.Parallel()

	verifier, err := NewProofVerifier(agentBase)
	require.NoError(t, err)

	now := time.Now()
	verifier.now = func() time.Time { return now }

	require.NoError(t, verifier.remember("jkt", "first"))

	for i := range maxSeenProofs {
		require.NoError(t, verifier.remember("jkt", strconv.Itoa(i)))
	}

	// A full cache forgets its oldest proof rather than refuse callers.
	assert.Len(t, verifier.seen, maxSeenProofs)
	require.NoError(t, verifier.remember("jkt", "first"))
	require.ErrorContains(t, verifier.remember("jkt", strconv.Itoa(maxSeenProofs-1)), "already used")
}

func TestProofVerifierForgetsAProofAfterTheWindow(t *testing.T) {
	t.Parallel()

	verifier, err := NewProofVerifier(agentBase)
	require.NoError(t, err)

	now := time.Now()
	verifier.now = func() time.Time { return now }

	require.NoError(t, verifier.remember("jkt", "a"))

	// The latest instant a proof can still pass the iat check is inside seenFor.
	now = now.Add(proofMaxAge + 2*proofLeeway)

	require.ErrorContains(t, verifier.remember("jkt", "a"), "already used")

	now = now.Add(2 * time.Second)

	require.NoError(t, verifier.remember("jkt", "a"))
	assert.Len(t, verifier.seen, 1)
}

func TestNewProofVerifierValidatesTheBaseURL(t *testing.T) {
	t.Parallel()

	for _, bad := range []string{"", "/run", "ftp://agent", "http://u@agent", "http://agent?x=1", "http://agent#y"} {
		_, err := NewProofVerifier(bad)
		require.Error(t, err, bad)
	}
}

// TestAgentChainChecksTheProofOnArrival sends an on-behalf-of token from one
// agent to another. The receiving agent checks the proof with a ProofVerifier
// and gets the token it then exchanges.
func TestAgentChainChecksTheProofOnArrival(t *testing.T) {
	t.Parallel()

	f := newFakeIssuer(t)
	issuer, err := NewIssuer(f.tokenURL(), writeAssertion(t, t.TempDir(), f.assertion), WithExperimentalDPoP())
	require.NoError(t, err)

	received := make(chan string, 1)
	agentB := httptest.NewUnstartedServer(nil)

	verifier, err := NewProofVerifier("http://" + agentB.Listener.Addr().String())
	require.NoError(t, err)

	agentB.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		token, err := verifier.SubjectToken(r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusUnauthorized)

			return
		}

		received <- token

		w.WriteHeader(http.StatusNoContent)
	})
	agentB.Start()
	t.Cleanup(agentB.Close)

	delegation, err := issuer.OnBehalfOf(subject, nextHop, []string{"read"}, nil)
	require.NoError(t, err)

	require.Equal(t, http.StatusNoContent, getStatus(t, &http.Client{Transport: delegation}, agentB.URL+"/run?step=1"))

	token := <-received

	f.mu.Lock()
	defer f.mu.Unlock()

	assert.Contains(t, f.bound, token)
}

// craftedProof returns a proof with the header and the claims, signed by key.
func craftedProof(t *testing.T, key *ecdsa.PrivateKey, header map[string]any, claims proofClaims, sigLen int) string {
	t.Helper()

	headerJSON, err := json.Marshal(header)
	require.NoError(t, err)

	claimsJSON, err := json.Marshal(claims)
	require.NoError(t, err)

	input := base64.RawURLEncoding.EncodeToString(headerJSON) + "." + base64.RawURLEncoding.EncodeToString(claimsJSON)
	digest := sha256.Sum256([]byte(input))

	r, sig, err := ecdsa.Sign(rand.Reader, key, digest[:])
	require.NoError(t, err)

	signature := make([]byte, 64)
	r.FillBytes(signature[:32])
	sig.FillBytes(signature[32:])

	return input + "." + base64.RawURLEncoding.EncodeToString(signature[:sigLen])
}

func TestProofVerifierRefusesABadProofHeader(t *testing.T) {
	t.Parallel()

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)

	jwk, err := publicKeyJWK(&key.PublicKey)
	require.NoError(t, err)

	jkt, err := jwkThumbprint(jwk)
	require.NoError(t, err)

	token := testJWT(t, "user", "", jkt)
	good := proofClaims{JTI: "j", HTM: http.MethodPost, HTU: agentBase + "/run", IAT: time.Now().Unix(), ATH: accessTokenHash(token)}
	jwkMap := map[string]any{"kty": "EC", "crv": "P-256", "x": jwk.X, "y": jwk.Y}
	withJWK := func(change func(map[string]any)) map[string]any {
		m := maps.Clone(jwkMap)
		change(m)

		return m
	}

	tests := []struct {
		name   string
		header map[string]any
		claims proofClaims
		sigLen int
		want   string
	}{
		{name: "valid", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": jwkMap}, claims: good, sigLen: 64},
		{name: "alg none", header: map[string]any{"typ": "dpop+jwt", "alg": "none", "jwk": jwkMap}, claims: good, sigLen: 64, want: "ES256"},
		{name: "other typ", header: map[string]any{"typ": "JWT", "alg": "ES256", "jwk": jwkMap}, claims: good, sigLen: 64, want: "dpop+jwt"},
		{name: "other curve", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": withJWK(func(m map[string]any) { m["crv"] = "P-384" })}, claims: good, sigLen: 64, want: "P-256"},
		{name: "bad coordinates", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": withJWK(func(m map[string]any) { m["x"] = "AAAA" })}, claims: good, sigLen: 64, want: "coordinates"},
		{name: "private key", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": withJWK(func(m map[string]any) { m["d"] = "AAAA" })}, claims: good, sigLen: 64, want: "private key"},
		{name: "critical parameters", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "crit": []string{"x"}, "jwk": jwkMap}, claims: good, sigLen: 64, want: "critical"},
		{name: "short signature", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": jwkMap}, claims: good, sigLen: 63, want: "not ES256"},
		{name: "no jti", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": jwkMap}, claims: proofClaims{HTM: good.HTM, HTU: good.HTU, IAT: good.IAT, ATH: good.ATH}, sigLen: 64, want: "jti"},
		{name: "long jti", header: map[string]any{"typ": "dpop+jwt", "alg": "ES256", "jwk": jwkMap}, claims: proofClaims{JTI: strings.Repeat("j", maxProofJTI+1), HTM: good.HTM, HTU: good.HTU, IAT: good.IAT, ATH: good.ATH}, sigLen: 64, want: "jti"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			verifier, err := NewProofVerifier(agentBase)
			require.NoError(t, err)

			req := httptest.NewRequestWithContext(t.Context(), http.MethodPost, agentBase+"/run", nil)
			req.Header.Set("Authorization", "DPoP "+token)
			req.Header.Set("DPoP", craftedProof(t, key, tt.header, tt.claims, tt.sigLen))

			_, err = verifier.SubjectToken(req)
			if tt.want == "" {
				require.NoError(t, err)

				return
			}

			require.ErrorContains(t, err, tt.want)
		})
	}
}

func TestProofVerifierIATWindowEdges(t *testing.T) {
	t.Parallel()

	signer, jkt := testSigner(t)
	token := testJWT(t, "user", "", jkt)
	now := time.Unix(time.Now().Unix(), 0)

	for offset, ok := range map[time.Duration]bool{
		-proofMaxAge - proofLeeway:               true,
		-proofMaxAge - proofLeeway - time.Second: false,
		proofLeeway:                              true,
		proofLeeway + time.Second:                false,
	} {
		verifier, err := NewProofVerifier(agentBase)
		require.NoError(t, err)

		verifier.now = func() time.Time { return now }

		_, err = verifier.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/run", token, now.Add(offset)))
		if ok {
			require.NoError(t, err, offset)
		} else {
			require.ErrorContains(t, err, "iat", offset)
		}
	}
}

func TestProofVerifierURLShapes(t *testing.T) {
	t.Parallel()

	signer, jkt := testSigner(t)
	token := testJWT(t, "user", "", jkt)

	// A base URL with a path prefix.
	verifier, err := NewProofVerifier(agentBase + "/agent-b/")
	require.NoError(t, err)

	_, err = verifier.SubjectToken(agentRequest(t, signer, "/run", agentBase+"/agent-b/run", token, time.Now()))
	require.NoError(t, err)

	// A request with no path signs "/" and the server sees "/".
	verifier, err = NewProofVerifier(agentBase)
	require.NoError(t, err)

	target, err := url.Parse(agentBase)
	require.NoError(t, err)
	assert.Equal(t, agentBase+"/", proofTarget(target))

	_, err = verifier.SubjectToken(agentRequest(t, signer, "/", agentBase, token, time.Now()))
	require.NoError(t, err)
}

func TestProofVerifierChecksTheReceivedPath(t *testing.T) {
	t.Parallel()

	signer, jkt := testSigner(t)
	token := testJWT(t, "user", "", jkt)

	verifier, err := NewProofVerifier(agentBase)
	require.NoError(t, err)

	var got error

	// The proof is for /run; StripPrefix turns /admin/run into /run, but the
	// verifier checks the target the server received.
	handler := http.StripPrefix("/admin", http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		_, got = verifier.SubjectToken(r)
	}))

	req := agentRequest(t, signer, "/admin/run", agentBase+"/run", token, time.Now())
	req.RequestURI = "/admin/run"
	handler.ServeHTTP(httptest.NewRecorder(), req)
	require.ErrorContains(t, got, "htu")
}
