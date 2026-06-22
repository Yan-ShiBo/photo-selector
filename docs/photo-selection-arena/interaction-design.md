# Interaction Design

## Arena Controls

The arena separates navigation, zooming, and selection:

- Click photo: cycle zoom.
- Double-click photo: toggle 1x/2x zoom.
- Zoom button: cycle zoom.
- Left arrow or `选左` button: choose the left image.
- Right arrow or `选右` button: choose the right image.
- Up arrow: keep both.
- Down arrow: discard both.
- `[` and `]`: discard only the left or right image.
- `S`: skip the current group for later.
- `Shift+Z`: undo.

The left/right choose buttons are static HTML elements. This avoids broken controls if JavaScript initialization order changes.

## Group Context

The header shows total arena progress as groups, and the group metadata shows progress inside the current group. This gives users a clear sense of:

- total similar-photo groups;
- current group position;
- how many photos in the current group have already been decided;
- how many remain in the current group.

## AI Compare Panel

The AI compare panel is a fixed floating control near the bottom of the arena. It should not push the photo layout or hide the main pair. It has three states:

- idle: button enabled;
- loading: spinner and "Qwen3 is comparing" text;
- result: visible difference and recommendation text.

When the current pair changes, pending compare results are invalidated by a sequence number so old responses cannot overwrite a new group.
