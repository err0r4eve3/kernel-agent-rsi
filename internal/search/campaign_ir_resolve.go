package search

import (
	"context"
	"fmt"
	"strings"
)

// ResolveCandidateIRPath maps a virtual candidate reference ("root", "baseline", "best", or a
// submission ID belonging to the active campaign) to its cached lowered-IR artifact path.
// Returns matched=false when ref is not a recognized virtual candidate identifier so callers can
// fall back to normal filesystem path resolution.
func (s *CampaignService) ResolveCandidateIRPath(ctx context.Context, campaignID, ref string) (string, bool, error) {
	ref = strings.TrimSpace(ref)
	if s == nil || s.Root == "" || ref == "" || strings.ContainsAny(ref, `/\`) || ref == "." || ref == ".." {
		return "", false, nil
	}
	o, closeDB, err := s.open(ctx, campaignID)
	if err != nil {
		return "", false, nil
	}
	defer closeDB()

	low := strings.ToLower(ref)
	switch low {
	case "root", "baseline":
		if p := nonEmpty(findCachedIRForSHA(o.Dir, o.contract.BaselineSHA256), strings.TrimSpace(o.spec.Optimize.IRFilePath)); p != "" {
			return p, true, nil
		}
		return "", true, fmt.Errorf("candidate %q has no cached lowered IR artifact (pure eager baseline or not yet compiled)", ref)
	case "best":
		arch, aerr := loadLedgerSanitizedArchive(ctx, o)
		if aerr != nil {
			return "", true, aerr
		}
		if arch != nil {
			if best := arch.Best(); best != nil && best.ID != "" && best.ID != "root" {
				if p := findCachedIRForSHA(o.Dir, best.SourceHash); p != "" {
					return p, true, nil
				}
				return "", true, fmt.Errorf("best candidate %q has no cached lowered IR artifact yet", best.ID)
			}
		}
		if p := nonEmpty(findCachedIRForSHA(o.Dir, o.contract.BaselineSHA256), strings.TrimSpace(o.spec.Optimize.IRFilePath)); p != "" {
			return p, true, nil
		}
		return "", true, fmt.Errorf("candidate %q has no cached lowered IR artifact yet", ref)
	}

	sub, serr := o.DB.GetSubmission(ctx, ref)
	if serr != nil || sub.CampaignID != o.ID {
		return "", false, nil
	}
	if p := findCachedIRForSHA(o.Dir, sub.SourceSHA256); p != "" {
		return p, true, nil
	}
	return "", true, fmt.Errorf("submission %q has no cached lowered IR artifact (compile failed, pure eager source, or shared-caches cleaned after campaign close)", ref)
}
