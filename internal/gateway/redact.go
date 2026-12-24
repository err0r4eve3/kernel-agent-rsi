package gateway

import (
	"errors"
	"fmt"
	"net/url"
	"regexp"
	"strings"
)

var embeddedURLRe = regexp.MustCompile(`https?://[^\s"'<>]+`)

// RedactURL strips userinfo, query parameters (?key=..., ?token=..., etc.), and fragments
// from raw URLs so API keys or signed tokens passed in query strings never enter logs,
// telemetry, OTel/probe attributes, or error messages (NeMo Gym v0.7.1 PR #7379).
func RedactURL(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	u, err := url.Parse(trimmed)
	if err != nil || u.Scheme == "" || u.Host == "" {
		// Fallback: strip everything from '?' or '#' onward if URL parsing fails.
		if idx := strings.IndexAny(trimmed, "?#"); idx >= 0 {
			trimmed = trimmed[:idx]
		}
		return trimmed
	}
	u.User = nil
	u.RawQuery = ""
	u.ForceQuery = false
	u.Fragment = ""
	return u.String()
}

// RedactErrorString scrubs embedded HTTP(S) URLs inside arbitrary error messages so
// query-string secrets and userinfo credentials never leak into traces or probe reasons.
func RedactErrorString(msg string) string {
	if msg == "" {
		return ""
	}
	return embeddedURLRe.ReplaceAllStringFunc(msg, func(hit string) string {
		// Preserve trailing punctuation such as `":` or `),` outside the URL.
		trail := ""
		for len(hit) > 0 {
			last := hit[len(hit)-1]
			if last == ')' || last == ']' || last == ',' || last == ';' || last == ':' {
				trail = string(last) + trail
				hit = hit[:len(hit)-1]
			} else {
				break
			}
		}
		return RedactURL(hit) + trail
	})
}

type redactedTransportError struct {
	msg   string
	cause error
}

func (e *redactedTransportError) Error() string { return e.msg }
func (e *redactedTransportError) Unwrap() error { return e.cause }

// RedactTransportError strips query strings and userinfo from *url.Error and any embedded
// URLs while preserving Unwrap() for context.Canceled / context.DeadlineExceeded checks.
func RedactTransportError(err error) error {
	if err == nil {
		return nil
	}
	var ue *url.Error
	if errors.As(err, &ue) {
		safeURL := RedactURL(ue.URL)
		innerMsg := ""
		if ue.Err != nil {
			innerMsg = RedactErrorString(ue.Err.Error())
		}
		var msg string
		if safeURL != "" {
			msg = fmt.Sprintf("%s %q: %s", ue.Op, safeURL, innerMsg)
		} else {
			msg = fmt.Sprintf("%s: %s", ue.Op, innerMsg)
		}
		return &redactedTransportError{msg: msg, cause: ue.Err}
	}
	return &redactedTransportError{
		msg:   RedactErrorString(err.Error()),
		cause: err,
	}
}
