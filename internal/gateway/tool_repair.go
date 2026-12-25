package gateway

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"strings"

	"github.com/err0r4eve3/kernel-agent-rsi/internal/patch"
)

var (
	hardQuotaRe = regexp.MustCompile(`(?i)insufficient[_ ]quota|billing_hard_limit_reached|budget[_ ]?(?:has been )?exceeded|(?:insufficient|out of) (?:credits|balance)|exceeded your current quota.{0,80}billing`)
	authErrRe   = regexp.MustCompile(`(?i)unauthorized|forbidden|invalid api key|token_not_found_in_db|(?:http|status code)\s*[: ]\s*40[13]\b`)
	toolJSONRe  = regexp.MustCompile(`(?i)(?:function[._ ]arguments|tool(?: call)? arguments).{0,100}(?:valid json|json pars)`)
	hotspotRe   = regexp.MustCompile(`(?m)(?:while\s*\(\s*K\b|for\s*\(\s*(?:int|size_t)\b|__global__|@triton\.jit|^\s*def\s+[A-Za-z_])`)
)

const toolRepairInstructions = `Propose one minimal edit against the supplied parent source excerpt.
You have no tools. Return plain text with these header lines, followed by one or more literal replacement blocks:
METHOD <short stable method ID>
HYPOTHESIS <one line stating the mechanism and expected effect>
<<<<<<< SEARCH
<unique exact text copied from the parent source>
=======
<replacement text>
>>>>>>> REPLACE
Return only the proposal with each delimiter on its own line.`

// isHardQuotaExhausted distinguishes permanent billing/quota HTTP 429 errors from transient rate limits.
func isHardQuotaExhausted(status int, body string) bool {
	return status == http.StatusTooManyRequests && hardQuotaRe.MatchString(body)
}

// isMalformedToolArgsError detects gateway rejections of invalid JSON in function/tool call arguments.
func isMalformedToolArgsError(status int, detail string) bool {
	if status == http.StatusUnauthorized || status == http.StatusForbidden {
		return false
	}
	if authErrRe.MatchString(detail) {
		return false
	}
	low := strings.ToLower(detail)
	if strings.Contains(low, "invalid_function_arguments") || toolJSONRe.MatchString(low) {
		return true
	}
	if strings.Contains(low, "unexpected content after document") {
		for _, kw := range []string{"function.arguments", "tool call", "function call", "tool arguments"} {
			if strings.Contains(low, kw) {
				return true
			}
		}
	}
	return false
}

// extractHotspotWindow extracts a bounded source window around the kernel hotspot (K-loop / entry).
func extractHotspotWindow(src string, maxBytes int) string {
	if maxBytes <= 0 {
		maxBytes = 12000
	}
	if len(src) <= maxBytes {
		return src
	}
	lines := strings.Split(src, "\n")
	startLine := 0
	if loc := hotspotRe.FindStringIndex(src); loc != nil {
		lineNum := strings.Count(src[:loc[0]], "\n")
		if lineNum > 10 {
			startLine = lineNum - 10
		}
	}
	var sb strings.Builder
	for i := startLine; i < len(lines); i++ {
		if sb.Len()+len(lines[i])+1 > maxBytes {
			break
		}
		if i > startLine {
			sb.WriteByte('\n')
		}
		sb.WriteString(lines[i])
	}
	if sb.Len() == 0 {
		return src[:min(len(src), maxBytes)]
	}
	return sb.String()
}

// repairMalformedToolCall performs at most one tool-free plain-text SEARCH/REPLACE retry
// using the same profile when the gateway rejects tool-call argument JSON.
func (c *LLMClient) repairMalformedToolCall(
	ctx context.Context,
	profile RoleProfile,
	req ChatRequest,
	mode ThinkingMode,
	prior ChatResponse,
) (ChatResponse, error) {
	excerpt := extractHotspotWindow(req.ToolFreeFallbackSource, 12000)
	msgs := make([]Message, 0, len(req.Messages)+2)
	msgs = append(msgs, Message{Role: "system", Content: toolRepairInstructions})
	msgs = append(msgs, req.Messages...)
	msgs = append(msgs, Message{
		Role:    "user",
		Content: "The previous tool call had invalid JSON arguments. Return the edit as plain text SEARCH/REPLACE blocks against this exact parent source excerpt:\n\n" + excerpt,
	})
	repairReq := ChatRequest{
		Role:               req.Role,
		Messages:           msgs,
		MaxTokens:          req.MaxTokens,
		Temperature:        req.Temperature,
		ThinkingOverride:   mode,
		Stream:             req.Stream,
		Tools:              nil,
		ToolChoice:         nil,
		ResponseFormatJSON: nil,
		ResponseSchema:     nil,
		GuidedJSON:         nil,
	}
	resp, err := c.executeOnceWithStrip(ctx, profile, repairReq, mode)
	if err != nil {
		resp.Usage.add(prior.Usage)
		return resp, err
	}
	prop, perr := patch.ParseTextEditProposal(resp.Content)
	if perr != nil {
		resp.Usage.add(prior.Usage)
		return resp, fmt.Errorf("tool-free text repair failed to parse SEARCH/REPLACE: %w", perr)
	}
	updated, aerr := patch.ApplyEdits(req.ToolFreeFallbackSource, prop.Edits)
	if aerr != nil {
		resp.Usage.add(prior.Usage)
		return resp, fmt.Errorf("tool-free text repair failed to apply edits: %w", aerr)
	}
	resp.Usage.add(prior.Usage)
	resp.TotalMs += prior.TotalMs
	resp.ToolJSONRepaired = true
	resp.RepairedSource = updated
	resp.RepairedMethod = prop.Method
	resp.RepairedHypothesis = prop.Hypothesis
	return resp, nil
}
