//! The automatic full rebuild of `dx serve`.
//!
//! Some edits cannot get to the running app as a patch. Examples are an edit in a crate that is
//! not in the workspace, an edit that changes the layout of a type, and a patch that the linker
//! or the patch engine refuses. For these edits, dx schedules a full rebuild.
//!
//! dx starts the rebuild only after a quiet period without file changes. Each file change
//! before the start moves the start to the end of a new quiet period. A file change during an
//! automatic rebuild stops that rebuild, and dx doubles the quiet period, up to `MAX_QUIET`.
//! The quiet period goes back to `BASE_QUIET` when an automatic rebuild completes. Thus an
//! agent that edits files for some minutes causes few full builds, and a single edit causes a
//! rebuild after `BASE_QUIET`.

use std::time::Duration;
use tokio::time::Instant;

/// The quiet period before the first automatic rebuild of a series.
const BASE_QUIET: Duration = Duration::from_secs(1);

/// The longest quiet period. A series of stopped rebuilds doubles the quiet period up to this value.
const MAX_QUIET: Duration = Duration::from_secs(32);

pub(crate) struct AutoRebuild {
    /// The rebuild that waits for the end of its quiet period.
    pending: Option<PendingRebuild>,
    /// The reason of the automatic rebuild that runs now. `None` when no automatic rebuild runs.
    running: Option<String>,
    /// The quiet period that the next call of `schedule` uses.
    quiet: Duration,
}

struct PendingRebuild {
    reason: String,
    due: Instant,
}

impl Default for AutoRebuild {
    fn default() -> Self {
        Self {
            pending: None,
            running: None,
            quiet: BASE_QUIET,
        }
    }
}

impl AutoRebuild {
    /// Schedule a rebuild at the end of a new quiet period. If a rebuild waits already, it keeps
    /// its reason and dx moves its start to the end of the new quiet period. Returns the quiet
    /// period and true when no rebuild waited before.
    pub(crate) fn schedule(&mut self, reason: String) -> (Duration, bool) {
        let due = Instant::now() + self.quiet;
        let new = match &mut self.pending {
            Some(pending) => {
                pending.due = due;
                false
            }
            None => {
                self.pending = Some(PendingRebuild { reason, due });
                true
            }
        };
        (self.quiet, new)
    }

    /// The reason of the rebuild that waits.
    pub(crate) fn pending_reason(&self) -> Option<&str> {
        self.pending.as_ref().map(|pending| pending.reason.as_str())
    }

    /// The end of the quiet period of the rebuild that waits.
    pub(crate) fn due(&self) -> Option<Instant> {
        self.pending.as_ref().map(|pending| pending.due)
    }

    /// Take the rebuild that waits. The caller starts the build and then calls `set_running`.
    pub(crate) fn take_pending(&mut self) -> Option<String> {
        self.pending.take().map(|pending| pending.reason)
    }

    pub(crate) fn set_running(&mut self, reason: String) {
        self.running = Some(reason);
    }

    /// Stop the automatic rebuild that runs, because a file changed. Doubles the quiet period
    /// and returns the reason of the stopped rebuild. Returns `None` when no automatic rebuild
    /// runs.
    pub(crate) fn interrupt(&mut self) -> Option<String> {
        let reason = self.running.take()?;
        self.quiet = (self.quiet * 2).min(MAX_QUIET);
        Some(reason)
    }

    /// Record the end of a full build. If the build was an automatic rebuild, the next series
    /// starts with `BASE_QUIET` again.
    pub(crate) fn finished(&mut self) {
        if self.running.take().is_some() {
            self.quiet = BASE_QUIET;
        }
    }

    /// Forget the rebuild that waits and the rebuild that runs. A manual full rebuild replaces both.
    pub(crate) fn cancel(&mut self) {
        self.pending = None;
        self.running = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_period_doubles_on_interrupt_and_resets_on_finish() {
        let mut auto = AutoRebuild::default();
        assert_eq!(auto.schedule("a".into()), (BASE_QUIET, true));
        // A second schedule keeps the first reason.
        assert_eq!(auto.schedule("b".into()), (BASE_QUIET, false));
        assert_eq!(auto.take_pending().as_deref(), Some("a"));
        auto.set_running("a".into());

        assert_eq!(auto.interrupt().as_deref(), Some("a"));
        assert_eq!(auto.schedule("a".into()), (BASE_QUIET * 2, true));
        auto.take_pending();
        auto.set_running("a".into());
        auto.finished();
        assert_eq!(auto.schedule("c".into()), (BASE_QUIET, true));
    }

    #[test]
    fn quiet_period_stops_at_max() {
        let mut auto = AutoRebuild::default();
        for _ in 0..10 {
            auto.set_running("a".into());
            auto.interrupt();
        }
        assert_eq!(auto.schedule("a".into()).0, MAX_QUIET);
    }

    #[test]
    fn interrupt_without_a_running_rebuild_does_nothing() {
        let mut auto = AutoRebuild::default();
        assert_eq!(auto.interrupt(), None);
        assert_eq!(auto.schedule("a".into()).0, BASE_QUIET);
    }
}
