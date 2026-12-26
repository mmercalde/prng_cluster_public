## Before the first stage
On VM101, open the real stream folder at `/home/michael/distributed_prng_analysis`.
`cd /home/michael/distributed_prng_analysis`
`source ~/venvs/torch/bin/activate`
Set `OPERATOR` to your name.
1. Look with `python3 scripts/outcome_known_setup.py /home/michael/distributed_prng_analysis "$OPERATOR"`.
2. If the look says setup would create or resume the files, run `python3 scripts/outcome_known_setup.py /home/michael/distributed_prng_analysis "$OPERATOR" --write`.
Read `predictions/outcome_known_setup.json` for the operator, UTC time, revision, and four initial file hashes.
If setup refuses, leave the named files in place and show the refusal to the lead before staging.
