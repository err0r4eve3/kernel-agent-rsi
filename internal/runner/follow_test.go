package runner

import (
	"fmt"
	"time"
)

// follow polls a started job until it leaves RUNNING or the timeout passes.
func follow(attemptDir string, timeout, poll time.Duration) (StatusResult, error) {
	deadline := time.Now().Add(timeout)
	for {
		st, err := Status(attemptDir)
		if err != nil || st.State != "RUNNING" {
			return st, err
		}
		if time.Now().After(deadline) {
			return st, fmt.Errorf("job still %s after %s", st.State, timeout)
		}
		time.Sleep(poll)
	}
}
