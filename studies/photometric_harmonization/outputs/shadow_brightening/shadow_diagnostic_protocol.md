# Input-shadow and clipping diagnostics

Specified before opening any fresh input-photo or reconstruction score. These are secondary image-level diagnostics. Use same-camera canonical photographs only during scoring and include the eleven non-anchor input cameras per object.

Compute luminance from sRGB decoded to linear RGB using coefficients 0.2126, 0.7152 and 0.0722. A recoverable darkened pixel is one whose observed raw luminance is at least 0.005, target luminance is at least 0.02 and at least twice the raw luminance, and the target peak channel is less than 0.99. This is a measurable exposure discrepancy; it can arise from illumination beyond cast shadows. Report coverage on all eligible photo coordinates and on the subset with positive frozen support. Report RGB RMSE on these fixed subsets along with whole-image error and observed bright-highlight clipping. Weight scenes equally.

With the trained two-stop head held fixed, cap its supported log gain at +1 stop immediately before its direct RGB transform. Compare its full export and capped export on the same photos. All gains up to one stop and all negative gains are identical in this contrast. Report the sRGB difference and number of quantized pixel values affected. This diagnoses whether the selected network actually exercised the additional range. This capped variant receives no reconstruction or validation selection.
