outdir="$4/analyze.$5/kmeans$6"
exec "${OPUS_ET_PYTHON:-python}" -m cryodrgn.commands.parse_pose_star "$1" \
    -D "$2" --Apix "$3" --labels "$outdir/labels.pkl" --outdir "$outdir/" "${@:7}"
