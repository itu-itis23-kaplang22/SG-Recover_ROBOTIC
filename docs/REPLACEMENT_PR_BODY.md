Replay inspection found two invalid perturbation settings: a four-command gripper override did not reliably release the object, while displacement at step 48 could move an already held object. This change gives object displacement its own step-24 onset and uses eight gripper commands beginning at step 48. Versioned two-condition rerun notebooks retain the original seeds and method configurations, preserve original evidence, and reject cross-protocol resume.

Adds a short silent presentation-demo exporter with measured episode validation, checkpoint hashing, explicit playback speed and provenance. No new recovery outcome is claimed. Square training code and archived experimental reports are unchanged.

Replacement for PR 3; do not merge PR 3. Head: `gonca/recovery-integration`. Review the complete diff against the intended base before merging.
