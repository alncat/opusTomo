analysis="$1/analyze.$2"
options=(--num-bodies "$6")
case "$3" in
    kmeans|joint)
        outdir="$analysis/kmeans$4"
        zfile="$outdir/centers.txt"
        if [ "$3" = joint ]; then zfile="$outdir/centers_joint.txt"; fi
        ;;
    pc)
        outdir="$analysis/pc$4"
        zfile="$outdir/z_pc.txt"
        ;;
    dpc)
        outdir="$1/defanalyze.$2/pc$4"
        zfile="$outdir/z_pc.txt"
        template="$analysis/kmeans$7/centers.txt"
        for f in "$zfile" "$template"; do
            if [ ! -f "$f" ]; then
                echo "eval_vol dpc: $f is missing -- run 'dsdsh analyze $1 ${2#filter.} <numpc> $7' first" >&2
                exit 1
            fi
        done
        options=(--deform --template-z "$template" --template-z-ind "$8")
        if [ -n "$6" ]; then options+=(--masks "$6"); fi
        ;;
    *)
        echo "Unknown reconstruction method: $3" >&2
        exit 2
        ;;
esac
if [ "${!#}" = --flip ]; then options+=(--flip); fi
exec "${OPUS_ET_PYTHON:-python}" -m cryodrgn.commands.eval_vol \
    --load "$1/weights.${2#filter.}.pkl" --config "$1/config.pkl" --zfile "$zfile" \
    -o "$outdir/" --Apix "$5" "${options[@]}"
