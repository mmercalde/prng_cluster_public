# The stops of the package after s917a: what is new or moved

The full list of the 37 stops of s915a is `STOPS_s915a.md`; its line numbers have moved, its answers stand except where a row below says otherwise. The question is the same: **who meets it when nothing of this setting is there?** SA = `utils/sequence_alignment.py`.

| Stop | New or moved | Who, without the setting |
|---|---|---|
| SA:189 `setting_of`: a retrain's clone whose source folder is not there | **new** | Nobody in the loop or a retrain: the live folder is there while its clone exists. **By hand:** somebody works in a leftover clone, or in a folder named `<x>_retrain_<y>` without a marker, and `<x>` is gone |
| SA:195 `setting_of`: the model's record here or in the source names the rule and no marker does | **new** | Nobody: only Step 5 in an aligned practice writes that name |
| Step 5 `:5166`: rows with a place in a folder without the setting | **new** | Nobody: only Step 3 in an aligned practice writes a place |
| SA:200 `setting_of`: the setting is asked for and this is no whole practice workspace | **wider:** also when the clone's own marker or `source` line is lost, and when a folder with another name names an aligned source | Nobody in the loop or a retrain. **By hand:** a real or old-style workspace that somebody makes from an aligned practice instead of the repository |
| SA:162 `_marker`: a marker that is there and cannot be read (stop 1 of s915a) | **wider:** the marker of the source is now read for every folder that names one, not for a retrain's clone only. Step 5 also meets a marker that is a link to nothing | As before: a folder with a damaged marker, also a real one, and its clone. **By hand, new:** a workspace made from a folder whose marker is damaged |
| Job maker's exit; Step 5's exit; Step 6's first refusal; harness; attribution | pass on the rows above | as the row they pass on |

**Counted:** 40 stops, 37 before. New stops that a run of the loop or a retrain on real draws can meet: **0**. That a person can meet by hand without having set anything: **3** (the three "by hand" rows).

**Run, not only read** (`tests/test_sequence_alignment_s909a.py`): `test_a_folder_that_never_had_the_setting_goes_on` (the four programs) and `test_every_real_folder_is_off`: live folder, real workspace, old practice and the clone of each; four kinds of record; the checkout that the marker names there and gone.

**As before the package's landing:** the first retrain check against a live model made before the landing is refused once, "the recipe has changed", because four program files change (s915a).
