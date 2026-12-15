exec "${OPUS_ET_PYTHON:-python}" -m cryodrgn.commands.parse_multi_pose_star "$1" \
    -D "$2" --Apix "$3" -o "${1%.star}_pose_euler.pkl" --masks "$4" --bodies "$5" "${@:6}"
