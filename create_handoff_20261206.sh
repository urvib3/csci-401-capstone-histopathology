#!/usr/bin/env bash
# Run with: bash ./create_handoff_20261206.sh
# Writes only to the handoff destination; never removes or overwrites outputs.
set -euo pipefail
set -o noclobber
umask 077

repo=/scratch2/rnene/rnene/csci401/csci-401-capstone-histopathology
dest=/scratch2/rnene/handoff_20261206
expected_protocol_sha=0ec5cd1f5653fbcda31e496d65b1338fa7537c967f661c2910252ca99b693b8d
names=(
  fullres_multiscale_val_20261115
  fullres_followup_val_20261129
  fullres_corrections_20261122
)

trap 'printf "ERROR: handoff incomplete (line %s). Any partial outputs were left in place; nothing was deleted.\n" "$LINENO" >&2' ERR

cd "$repo"
for name in "${names[@]}"; do
  if [[ ! -d "data/$name" ]]; then
    printf 'Missing source directory: %s\n' "data/$name" >&2
    exit 1
  fi
done

printf 'Checking published protocol hash...\n'
printf '%s  %s\n' "$expected_protocol_sha" \
  data/fullres_followup_val_20261129/protocol.json | sha256sum -c -

inputs=data/fullres_multiscale_val_20261115/inputs
npz_count=$(find "$inputs" -type f -name '*.npz' -printf '.' | wc -c)
file_count=$(find "$inputs" -type f -printf '.' | wc -c)
printf 'Inputs: %s NPZ files; %s total regular files (including JSON).\n' \
  "$npz_count" "$file_count"
if (( npz_count != 3229 )); then
  printf 'Stopping: expected 3,229 NPZ inputs.\n' >&2
  exit 1
fi

for file in SHA256SUMS "${names[@]/%/.tar}"; do
  if [[ -e "$dest/$file" || -L "$dest/$file" ]]; then
    printf 'Stopping: refusing to overwrite %s\n' "$dest/$file" >&2
    exit 1
  fi
done

mkdir -p "$dest"
for name in "${names[@]}"; do
  printf '\nArchiving %s...\n' "$name"
  tar --atime-preserve=system -cf - -- "data/$name" > "$dest/$name.tar"
done

cd "$dest"
printf '\nWriting archive checksums...\n'
sha256sum -- "${names[@]/%/.tar}" > SHA256SUMS
printf '\nVerifying archive checksums...\n'
sha256sum -c SHA256SUMS
printf '\nSHA256SUMS:\n'
cat SHA256SUMS
printf '\nArchive sizes:\n'
ls -lh -- "${names[@]/%/.tar}"
stat --printf='%n: %s bytes\n' -- "${names[@]/%/.tar}"
printf '\nComplete. Archives and SHA256SUMS are in %s\n' "$dest"
