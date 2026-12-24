package relay

import (
	_ "embed"
	"encoding/json"
	"mime"
	"net"
	"net/http"
	"net/url"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/gateway"
)

//go:embed web/index.html
var indexHTML []byte

// Server is the local relay console: view the outbound digest, paste the advisor reply,
// preview and enqueue cards, sync results, skip cards, and copy AKA briefs.
type Server struct {
	Digest      DigestInput
	SummaryPath string
	// AllowedHosts are the non-loopback host names or IPs the console may be addressed by.
	AllowedHosts []string
}

// Handler returns the HTTP routes. Bind it to loopback only; it has no authentication.
// Requests are limited to this origin so other web pages in the operator's browser cannot
// read the digest or write cards into the intranet model's prompt.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(indexHTML)
	})
	mux.HandleFunc("GET /api/digest", func(w http.ResponseWriter, r *http.Request) {
		in := s.Digest
		if g := r.URL.Query().Get("goal"); g != "" {
			in.Goal = g
		}
		text, err := BuildDigest(in)
		reply(w, map[string]any{"text": text, "bytes": len(text)}, err)
	})
	mux.HandleFunc("POST /api/parse", func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Text string }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			reply(w, nil, err)
			return
		}
		cards, err := ParseAdvice(body.Text)
		reply(w, map[string]any{"cards": cards}, err)
	})
	mux.HandleFunc("POST /api/enqueue", func(w http.ResponseWriter, r *http.Request) {
		var body struct{ Text, Origin string }
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			reply(w, nil, err)
			return
		}
		cards, err := ParseAdvice(body.Text)
		if err != nil {
			reply(w, nil, err)
			return
		}
		origin := firstNonEmpty(body.Origin, "web")
		if strings.HasPrefix(origin, "http://") || strings.HasPrefix(origin, "https://") {
			origin = gateway.RedactURL(origin)
		}
		added, err := s.Digest.Queue.Enqueue(cards, origin)
		reply(w, map[string]any{"added": added}, err)
	})
	mux.HandleFunc("GET /api/queue", func(w http.ResponseWriter, _ *http.Request) {
		cards, err := s.Digest.Queue.Load()
		reply(w, map[string]any{"cards": cards}, err)
	})
	mux.HandleFunc("POST /api/sync", func(w http.ResponseWriter, _ *http.Request) {
		n, err := s.Digest.Queue.Sync(s.SummaryPath)
		reply(w, map[string]any{"changed": n}, err)
	})
	mux.HandleFunc("POST /api/card/{id}/skip", func(w http.ResponseWriter, r *http.Request) {
		reply(w, map[string]any{"ok": true}, s.Digest.Queue.SetStatus(r.PathValue("id"), StatusSkipped))
	})
	mux.HandleFunc("GET /api/card/{id}/aka", func(w http.ResponseWriter, r *http.Request) {
		cards, err := s.Digest.Queue.Load()
		if err != nil {
			reply(w, nil, err)
			return
		}
		for _, c := range cards {
			if strings.EqualFold(c.ID, r.PathValue("id")) {
				reply(w, map[string]any{"text": ExportAKA(c)}, nil)
				return
			}
		}
		w.WriteHeader(http.StatusNotFound)
		reply(w, nil, errNotFound)
	})
	return s.guard(mux)
}

func (s *Server) guard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !s.hostAllowed(r.Host) {
			deny(w, http.StatusForbidden, "host not allowed (see serve --allow-host)")
			return
		}
		if strings.HasPrefix(r.URL.Path, "/api/") && !sameOrigin(r) {
			deny(w, http.StatusForbidden, "cross-origin request")
			return
		}
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			if ct, _, err := mime.ParseMediaType(r.Header.Get("Content-Type")); err != nil || ct != "application/json" {
				deny(w, http.StatusUnsupportedMediaType, "Content-Type must be application/json")
				return
			}
		}
		next.ServeHTTP(w, r)
	})
}

// hostAllowed accepts loopback names and the configured hosts on any port, which defeats
// DNS rebinding: a rebound page still sends its own host name.
func (s *Server) hostAllowed(hostport string) bool {
	host, _, err := net.SplitHostPort(hostport)
	if err != nil {
		host = strings.TrimSuffix(strings.TrimPrefix(hostport, "["), "]")
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
		return true
	}
	for _, h := range s.AllowedHosts {
		if strings.EqualFold(host, h) {
			return true
		}
	}
	return false
}

// sameOrigin rejects browser requests made by other origins. Non-browser clients send
// neither header and are accepted.
func sameOrigin(r *http.Request) bool {
	switch r.Header.Get("Sec-Fetch-Site") {
	case "", "same-origin", "none":
	default:
		return false
	}
	origin := r.Header.Get("Origin")
	if origin == "" {
		return true
	}
	u, err := url.Parse(origin)
	return err == nil && strings.EqualFold(u.Host, r.Host)
}

func deny(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": msg})
}

type relayErr string

func (e relayErr) Error() string { return string(e) }

const errNotFound = relayErr("card not found")

func reply(w http.ResponseWriter, v map[string]any, err error) {
	w.Header().Set("Content-Type", "application/json")
	if err != nil {
		if v == nil {
			v = map[string]any{}
		}
		v["error"] = gateway.RedactErrorString(err.Error())
	}
	_ = json.NewEncoder(w).Encode(v)
}
