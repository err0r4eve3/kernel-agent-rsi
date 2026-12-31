package gateway

import (
	"context"
	"fmt"
	"strings"
)

// Extractor asks one model for JSON that follows a schema.
type Extractor struct {
	role   string
	client *LLMClient
}

// NewExtractor returns nil when the endpoint or the model is not set.
func NewExtractor(role, baseURL, model string, allowNoAPIKey bool) *Extractor {
	baseURL, model = strings.TrimSpace(baseURL), strings.TrimSpace(model)
	if baseURL == "" || model == "" {
		return nil
	}
	temperature := 0.1
	return &Extractor{role: role, client: NewLLMClient(map[string]RoleProfile{role: {
		Name:               role,
		BaseURL:            baseURL,
		Model:              model,
		APIKeyEnv:          "OPENAI_API_KEY",
		AllowNoAPIKey:      allowNoAPIKey,
		ThinkingDialect:    DialectAuto,
		ThinkingMode:       ThinkingHigh,
		MaxTokens:          16384, // thinking and the answer share it
		Temperature:        &temperature,
		ResponseFormatJSON: true,
		GuidedJSON:         true,
		Concurrency:        2,
	}})}
}

// Extract returns the JSON text of the reply, in its repaired form when the reply needed a repair.
func (e *Extractor) Extract(ctx context.Context, sysPrompt, userPrompt string, schema map[string]any) (string, error) {
	resp, err := e.client.Chat(ctx, ChatRequest{
		Role: e.role,
		Messages: []Message{
			{Role: "system", Content: sysPrompt},
			{Role: "user", Content: userPrompt},
		},
		ResponseSchema: schema,
	})
	if err != nil {
		return "", err
	}
	if repaired := strings.TrimSpace(resp.RepairedSource); resp.ToolJSONRepaired && repaired != "" {
		return repaired, nil
	}
	if text := strings.TrimSpace(resp.Content); text != "" {
		return text, nil
	}
	return "", fmt.Errorf("%s returned empty content", e.role)
}
