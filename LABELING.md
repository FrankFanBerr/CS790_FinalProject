# Labeling rules

Every ROI gets exactly two polygons:

- `upper`: the bone at the top of the image.
- `lower`: the bone at the bottom of the image.

Rules:

1. Trace the outer edge of the bone (the bright cortical edge), including osteophytes
   that are attached to it.
2. The joint space between the bones is background. Where you can see a dark gap between
   the bones, leave it unlabeled, even when it is very narrow.
3. Where the two bones overlap in the image (common in MCP joints, where the base of the
   upper bone cups the round head of the lower bone), trace each bone's own full outline
   and let the polygons overlap. The conversion script assigns the overlap to `lower`.
4. Where the bone leaves the image, close the polygon along the image border.
5. Label only the two bones of the central joint. Ignore neighboring fingers and bones
   that enter from the side.
6. If both bones are identifiable but hard to trace (low contrast, blur, severe damage),
   draw your best estimate. Do not skip hard cases.
   If you cannot identify both bones of the joint at all (mislocated crop, mostly black or
   washed-out image), leave the ROI unlabeled and add its file name and the reason to
   `labels/excluded.txt`.
7. Test and val ROIs are always drawn from scratch and are reviewed by the other teammate.

Time log (`labels/time_log.csv`): one row per sitting, with method `scratch` or
`assisted` and the active minutes spent drawing or correcting.
