# Split definitions

[insar_landslide_splits.csv](insar_landslide_splits.csv) has one row per tile. Read identifiers as strings. To map a record to a local YOLO pair, left-pad `num` to six digits and append `.jpg` and `.txt`. The first row maps `S157_1_1054` to `000001`. Use the supplied assignments directly to recover the three splits.

| Column | Meaning |
|---|---|
| `num` | Local tile ID, unique across all splits |
| `orig_name` | Original filename without the extension |
| `base` | Source image shared by versions of the same tile |
| `area` | Filename prefix, such as `S157_1` |
| `aug` | Version suffix, with `orig` denoting an unsuffixed filename |
| `scale` | Nominal color scale magnitude in mm/year |
| `flipF` | Sign reversal indicated by F |
| `geomX` | Reflection across the anti-diagonal indicated by X |
| `n_box`, `n_small` | Counts of all boxes and small boxes in the audited tile |
| `label_sha1` | First 12 hexadecimal digits of the YOLO file checksum after removing carriage returns and stripping outer whitespace |
| `old_split` | Random assignment used by Awork and Bwork |
| `g1` | Grouped assignment with every version of a source image kept in the same subset |
| `g2` | Prefix-held-out assignment with all `S157_1` tiles in the test set and the other two prefixes divided by source image between training and validation |

The [rendering audit](tiles_name_rendering_mismatch.csv) identifies 86 `S157_1` tiles whose nominal `100FX` rendering is closer to the `80F` comparison than to `100F` under the recorded histogram distance. The list was reconstructed from the audit and has not been checked row by row against the original external list. Keep the original split assignments when reproducing the primary analysis.

For G1, 52 flagged tiles fall in training, 17 in validation and 17 in testing. For G2, all 86 fall in testing. The [sensitivity analysis](../evaluation/README.md) filters validation and test predictions after training.
