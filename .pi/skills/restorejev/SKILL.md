---
name: restorejev
description: Restore a local photograph, inspect RestoreJev's next action, or examine a restoration trace using the local RestoreJev server. Use only when the user requests image restoration or RestoreJev diagnostics.
---

# RestoreJev

Use the installed `restorejev` CLI from Pi's shell. The server owns the model
and tool pool. The input and output must be inside its configured workspace.

1. Run `restorejev status`. If the socket is offline, report that the service
   needs to be started. Do not download checkpoints, start training or upload images.
2. Use the requested goal. Default to `balanced` when unspecified. Use `fidelity`
   for preservation or `perceptual` for visual enhancement. Report the chosen goal.
3. For a single decision, run `restorejev decide "photo.png" --goal balanced`.
   A decision does not change the image. For restoration, check that the model is
   loaded and the missing list is empty. Then run
   `restorejev restore "photo.png" "photo-restored.png" --goal balanced`.
   Quote real paths as shell arguments. Choose an unused output name.
4. Return the output path, retained action IDs and whether the run ended by STOP
   or the six-decision limit. Report any missing tools or errors without substituting
   an action. Never fabricate quality scores. Use `apply` only for a specific tool
   explicitly requested by the user.
