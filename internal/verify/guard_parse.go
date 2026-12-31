package verify

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"
)

type guardTokKind int

const (
	gTokIdent guardTokKind = iota
	gTokStr
	gTokInt
	gTokLParen
	gTokRParen
	gTokLBracket
	gTokRBracket
	gTokComma
	gTokAnd
	gTokOr
	gTokNot
	gTokEq
	gTokNe
	gTokLt
	gTokLe
	gTokGt
	gTokGe
	gTokIn
	gTokTrue
	gTokFalse
)

type guardToken struct {
	kind guardTokKind
	str  string
	num  int64
}

func tokenizeGuard(input string) ([]guardToken, error) {
	if len(input) > guardMaxExprBytes {
		return nil, fmt.Errorf("guard expression length %d exceeds max %d bytes", len(input), guardMaxExprBytes)
	}
	runes := []rune(input)
	var out []guardToken
	for i := 0; i < len(runes); {
		ch := runes[i]
		if unicode.IsSpace(ch) {
			i++
			continue
		}
		switch ch {
		case '(':
			out = append(out, guardToken{kind: gTokLParen})
			i++
		case ')':
			out = append(out, guardToken{kind: gTokRParen})
			i++
		case '[':
			out = append(out, guardToken{kind: gTokLBracket})
			i++
		case ']':
			out = append(out, guardToken{kind: gTokRBracket})
			i++
		case ',':
			out = append(out, guardToken{kind: gTokComma})
			i++
		case '&':
			if i+1 < len(runes) && runes[i+1] == '&' {
				out = append(out, guardToken{kind: gTokAnd})
				i += 2
			} else {
				return nil, fmt.Errorf("unexpected single '&' (use '&&' or 'and')")
			}
		case '|':
			if i+1 < len(runes) && runes[i+1] == '|' {
				out = append(out, guardToken{kind: gTokOr})
				i += 2
			} else {
				return nil, fmt.Errorf("unexpected single '|' (use '||' or 'or')")
			}
		case '!':
			if i+1 < len(runes) && runes[i+1] == '=' {
				out = append(out, guardToken{kind: gTokNe})
				i += 2
			} else {
				out = append(out, guardToken{kind: gTokNot})
				i++
			}
		case '=':
			if i+1 < len(runes) && runes[i+1] == '=' {
				out = append(out, guardToken{kind: gTokEq})
				i += 2
			} else {
				return nil, fmt.Errorf("unexpected single '=' (use '==')")
			}
		case '<':
			if i+1 < len(runes) && runes[i+1] == '=' {
				out = append(out, guardToken{kind: gTokLe})
				i += 2
			} else {
				out = append(out, guardToken{kind: gTokLt})
				i++
			}
		case '>':
			if i+1 < len(runes) && runes[i+1] == '=' {
				out = append(out, guardToken{kind: gTokGe})
				i += 2
			} else {
				out = append(out, guardToken{kind: gTokGt})
				i++
			}
		case '"', '\'':
			quote := ch
			i++
			var sb strings.Builder
			closed := false
			for i < len(runes) {
				c := runes[i]
				if c == '\\' && i+1 < len(runes) {
					sb.WriteRune(runes[i+1])
					i += 2
					continue
				}
				if c == quote {
					closed = true
					i++
					break
				}
				sb.WriteRune(c)
				i++
			}
			if !closed {
				return nil, fmt.Errorf("unterminated string literal in guard expression")
			}
			out = append(out, guardToken{kind: gTokStr, str: sb.String()})
		default:
			if isASCIIDigit(ch) || (ch == '-' && i+1 < len(runes) && isASCIIDigit(runes[i+1])) {
				start := i
				i++
				for i < len(runes) && isASCIIDigit(runes[i]) {
					i++
				}
				raw := string(runes[start:i])
				v, err := strconv.ParseInt(raw, 10, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid integer '%s': %w", raw, err)
				}
				out = append(out, guardToken{kind: gTokInt, num: v})
			} else if isASCIIAlpha(ch) || ch == '_' {
				start := i
				i++
				for i < len(runes) && (isASCIIAlpha(runes[i]) || isASCIIDigit(runes[i]) || runes[i] == '_' || runes[i] == '.' || runes[i] == '-') {
					i++
				}
				low := strings.ToLower(string(runes[start:i]))
				switch low {
				case "and":
					out = append(out, guardToken{kind: gTokAnd})
				case "or":
					out = append(out, guardToken{kind: gTokOr})
				case "not":
					out = append(out, guardToken{kind: gTokNot})
				case "in":
					out = append(out, guardToken{kind: gTokIn})
				case "true":
					out = append(out, guardToken{kind: gTokTrue})
				case "false":
					out = append(out, guardToken{kind: gTokFalse})
				default:
					out = append(out, guardToken{kind: gTokIdent, str: low})
				}
			} else {
				return nil, fmt.Errorf("unexpected character '%c' in guard expression", ch)
			}
		}
	}
	return out, nil
}

func isASCIIDigit(r rune) bool { return r >= '0' && r <= '9' }
func isASCIIAlpha(r rune) bool { return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') }

type guardAtomKind int

const (
	gAtomIntCmp guardAtomKind = iota
	gAtomIntIn
	gAtomSymIn
)

type guardAtom struct {
	kind    guardAtomKind
	varName string
	intOp   guardTokKind
	intVal  int64
	intSet  []int64
	symSet  []string
	negated bool
}

func (a guardAtom) negate() guardAtom {
	out := a
	switch a.kind {
	case gAtomIntCmp:
		switch a.intOp {
		case gTokEq:
			out.intOp = gTokNe
		case gTokNe:
			out.intOp = gTokEq
		case gTokLt:
			out.intOp = gTokGe
		case gTokLe:
			out.intOp = gTokGt
		case gTokGt:
			out.intOp = gTokLe
		case gTokGe:
			out.intOp = gTokLt
		}
	case gAtomIntIn, gAtomSymIn:
		out.negated = !a.negated
	}
	return out
}

type guardExprKind int

const (
	gExprBool guardExprKind = iota
	gExprAtom
	gExprNot
	gExprAnd
	gExprOr
)

type guardExpr struct {
	kind    guardExprKind
	boolVal bool
	atom    guardAtom
	left    *guardExpr
	right   *guardExpr
}

type guardParser struct {
	tokens []guardToken
	pos    int
}

func (p *guardParser) peek() (guardToken, bool) {
	if p.pos < len(p.tokens) {
		return p.tokens[p.pos], true
	}
	return guardToken{}, false
}

func (p *guardParser) next() (guardToken, bool) {
	if p.pos < len(p.tokens) {
		t := p.tokens[p.pos]
		p.pos++
		return t, true
	}
	return guardToken{}, false
}

func (p *guardParser) parseOr(depth int) (*guardExpr, error) {
	if depth > guardMaxASTDepth {
		return nil, fmt.Errorf("guard expression exceeds max nesting depth")
	}
	left, err := p.parseAnd(depth + 1)
	if err != nil {
		return nil, err
	}
	for {
		tok, ok := p.peek()
		if !ok || tok.kind != gTokOr {
			break
		}
		p.next()
		right, rerr := p.parseAnd(depth + 1)
		if rerr != nil {
			return nil, rerr
		}
		left = &guardExpr{kind: gExprOr, left: left, right: right}
	}
	return left, nil
}

func (p *guardParser) parseAnd(depth int) (*guardExpr, error) {
	if depth > guardMaxASTDepth {
		return nil, fmt.Errorf("guard expression exceeds max nesting depth")
	}
	left, err := p.parseUnary(depth + 1)
	if err != nil {
		return nil, err
	}
	for {
		tok, ok := p.peek()
		if !ok || tok.kind != gTokAnd {
			break
		}
		p.next()
		right, rerr := p.parseUnary(depth + 1)
		if rerr != nil {
			return nil, rerr
		}
		left = &guardExpr{kind: gExprAnd, left: left, right: right}
	}
	return left, nil
}

func (p *guardParser) parseUnary(depth int) (*guardExpr, error) {
	if depth > guardMaxASTDepth {
		return nil, fmt.Errorf("guard expression exceeds max nesting depth")
	}
	if tok, ok := p.peek(); ok && tok.kind == gTokNot {
		p.next()
		inner, err := p.parseUnary(depth + 1)
		if err != nil {
			return nil, err
		}
		return &guardExpr{kind: gExprNot, left: inner}, nil
	}
	return p.parsePrimary(depth + 1)
}

func (p *guardParser) parsePrimary(depth int) (*guardExpr, error) {
	tok, ok := p.next()
	if !ok {
		return nil, fmt.Errorf("unexpected end of guard expression")
	}
	switch tok.kind {
	case gTokTrue:
		return &guardExpr{kind: gExprBool, boolVal: true}, nil
	case gTokFalse:
		return &guardExpr{kind: gExprBool, boolVal: false}, nil
	case gTokLParen:
		inner, err := p.parseOr(depth + 1)
		if err != nil {
			return nil, err
		}
		end, eok := p.next()
		if !eok || end.kind != gTokRParen {
			return nil, fmt.Errorf("expected closing ')' in guard expression")
		}
		return inner, nil
	case gTokIdent:
		return p.parseAtom(tok.str)
	default:
		return nil, fmt.Errorf("unexpected token in guard expression")
	}
}

func (p *guardParser) parseAtom(varName string) (*guardExpr, error) {
	isInt := isGuardIntVar(varName)
	opTok, ok := p.next()
	if !ok {
		return nil, fmt.Errorf("expected comparison operator after '%s'", varName)
	}
	switch opTok.kind {
	case gTokEq, gTokNe:
		if isInt {
			v, err := p.expectInt(varName)
			if err != nil {
				return nil, err
			}
			return &guardExpr{kind: gExprAtom, atom: guardAtom{kind: gAtomIntCmp, varName: varName, intOp: opTok.kind, intVal: v}}, nil
		}
		s, err := p.expectSym(varName)
		if err != nil {
			return nil, err
		}
		return &guardExpr{kind: gExprAtom, atom: guardAtom{kind: gAtomSymIn, varName: varName, symSet: []string{s}, negated: opTok.kind == gTokNe}}, nil
	case gTokLt, gTokLe, gTokGt, gTokGe:
		if !isInt {
			return nil, fmt.Errorf("relational operator on non-integer variable '%s'", varName)
		}
		v, err := p.expectInt(varName)
		if err != nil {
			return nil, err
		}
		return &guardExpr{kind: gExprAtom, atom: guardAtom{kind: gAtomIntCmp, varName: varName, intOp: opTok.kind, intVal: v}}, nil
	case gTokIn:
		return p.parseInList(varName, isInt, false)
	case gTokNot:
		inTok, iok := p.next()
		if !iok || inTok.kind != gTokIn {
			return nil, fmt.Errorf("expected 'in' after 'not' for variable '%s'", varName)
		}
		return p.parseInList(varName, isInt, true)
	default:
		return nil, fmt.Errorf("expected comparison operator after '%s'", varName)
	}
}

func (p *guardParser) expectInt(varName string) (int64, error) {
	tok, ok := p.next()
	if !ok || tok.kind != gTokInt {
		return 0, fmt.Errorf("expected integer literal for '%s'", varName)
	}
	return tok.num, nil
}

func (p *guardParser) expectSym(varName string) (string, error) {
	tok, ok := p.next()
	if !ok {
		return "", fmt.Errorf("expected string or symbolic literal for '%s'", varName)
	}
	switch tok.kind {
	case gTokStr, gTokIdent:
		return validateGuardSymVal(varName, tok.str)
	case gTokTrue:
		return validateGuardSymVal(varName, "true")
	case gTokFalse:
		return validateGuardSymVal(varName, "false")
	default:
		return "", fmt.Errorf("expected string or symbolic literal for '%s'", varName)
	}
}

func (p *guardParser) parseInList(varName string, isInt, negated bool) (*guardExpr, error) {
	lb, ok := p.next()
	if !ok || lb.kind != gTokLBracket {
		return nil, fmt.Errorf("expected '[' after 'in' for '%s'", varName)
	}
	if peek, pok := p.peek(); pok && peek.kind == gTokRBracket {
		p.next()
		return nil, fmt.Errorf("empty list in '%s in []'", varName)
	}
	if isInt {
		var vals []int64
		for {
			v, err := p.expectInt(varName)
			if err != nil {
				return nil, err
			}
			if !slices.Contains(vals, v) {
				vals = append(vals, v)
			}
			sep, sok := p.next()
			if !sok {
				return nil, fmt.Errorf("unterminated list for '%s'", varName)
			}
			if sep.kind == gTokComma {
				if peek, pok := p.peek(); pok && peek.kind == gTokRBracket {
					p.next()
					break
				}
				continue
			}
			if sep.kind == gTokRBracket {
				break
			}
			return nil, fmt.Errorf("expected ',' or ']' in list for '%s'", varName)
		}
		slices.Sort(vals)
		return &guardExpr{kind: gExprAtom, atom: guardAtom{kind: gAtomIntIn, varName: varName, intSet: vals, negated: negated}}, nil
	}
	var vals []string
	for {
		s, err := p.expectSym(varName)
		if err != nil {
			return nil, err
		}
		if !slices.Contains(vals, s) {
			vals = append(vals, s)
		}
		sep, sok := p.next()
		if !sok {
			return nil, fmt.Errorf("unterminated list for '%s'", varName)
		}
		if sep.kind == gTokComma {
			if peek, pok := p.peek(); pok && peek.kind == gTokRBracket {
				p.next()
				break
			}
			continue
		}
		if sep.kind == gTokRBracket {
			break
		}
		return nil, fmt.Errorf("expected ',' or ']' in list for '%s'", varName)
	}
	slices.Sort(vals)
	return &guardExpr{kind: gExprAtom, atom: guardAtom{kind: gAtomSymIn, varName: varName, symSet: vals, negated: negated}}, nil
}

func parseGuardExpr(raw string, defaultBool bool) (*guardExpr, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return &guardExpr{kind: gExprBool, boolVal: defaultBool}, nil
	}
	toks, err := tokenizeGuard(trimmed)
	if err != nil {
		return nil, err
	}
	if len(toks) == 0 {
		return &guardExpr{kind: gExprBool, boolVal: defaultBool}, nil
	}
	p := &guardParser{tokens: toks}
	expr, err := p.parseOr(0)
	if err != nil {
		return nil, err
	}
	if _, extra := p.peek(); extra {
		return nil, fmt.Errorf("unexpected trailing token in guard expression")
	}
	return expr, nil
}
