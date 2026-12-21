package relay

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"strings"
)

//go:embed web/index.html
var indexHTML []byte

// Server is the local relay console: view the outbound digest, paste the advisor reply,
// preview and enqueue cards, sync results, skip cards, and copy AKA briefs.
type Server struct {
	Digest      DigestInput
	SummaryPath string
}

// Handler returns the HTTP routes. Bind it to loopback only; it has no authentication.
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
		added, err := s.Digest.Queue.Enqueue(cards, firstNonEmpty(body.Origin, "web"))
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
	return mux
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
		v["error"] = err.Error()
	}
	_ = json.NewEncoder(w).Encode(v)
}
