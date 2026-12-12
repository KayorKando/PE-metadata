# Retired 2026-12-12. It ran the whole full Claude relabel (export, API calls, analyze) as Python on the Nano5 login
# node. Nano5 kills login-node work over 15 CPU minutes without warning, and repeated kills can suspend the account.
# Use instead (annotator_check/README.md, "Full relabel"):
#   Nano5 compute node: sbatch annotator_check/nano5_claude_full.sbatch export|analyze
#   Mac:                bash annotator_check/mac_claude_full.sh biorxiv|openreview pull|count|submit|status|fetch|push
echo "nano5_claude_env.sh is retired (login-node Python breaks Nano5's rules): see annotator_check/README.md, 'Full relabel'." >&2
return 1 2>/dev/null || exit 1
