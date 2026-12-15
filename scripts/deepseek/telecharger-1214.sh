#!/bin/bash
# Télécharge DeepSeek-V4.1-Flash-1214 d'Unsloth (UD-Q4_K_XL), sa table engram MXFP8 et son drafter DSpark, au
# besoin par un proxy, sans vérifier le certificat du site : un proxy transparent qui déchiffre le HTTPS présente
# le sien.
#
#   ./telecharger-1214.sh <dossier> [proxy]
#   ex. : ./telecharger-1214.sh /models http://proxy.exemple:3128
#
# Le certificat n'étant pas vérifié, chaque fichier l'est par son empreinte SHA-256, écrite dans ce script : celle
# que Hugging Face donne pour la révision d84dcdef du dépôt d'Unsloth. Un fichier changé en route est refusé. Les
# adresses désignent cette révision et non « main » : si Unsloth publie d'autres fichiers, ce sont encore ceux-ci
# qui viennent.
#
# Ce que fait le script :
#   1. il télécharge dans <dossier>/DeepSeek-V4.1-Flash-1214-GGUF les fichiers 1 à 7 et 9 du UD-Q4_K_XL, la table
#      engram MXFP8 (telle que DeepSeek la publie, de la même sorte que le fichier 8 du UD-Q4_K_XL de 1017) et le
#      drafter DSpark de 1214, environ 474 Gio ; relancé, il reprend où il s'était arrêté ;
#   2. il vérifie l'empreinte de chaque fichier ;
#   3. il fait de la table MXFP8 le fichier 8 sur 9 : il change les deux nombres de l'en-tête qui disent sa place,
#      comme le set_split.py d'Unsloth, sans exécuter celui-ci, qui viendrait par le même proxy ;
#   4. il affiche les commandes de llama-quantize qui suivent.
#
#   PROXY        le proxy, s'il n'est pas donné en argument (vide : aucun)
#   PARALLELE    fichiers téléchargés en même temps, 3 par défaut
#   MMPROJ=1     télécharge aussi l'encodeur d'images de 1214, dans <dossier>/mmproj-1214-F16.gguf
set -euo pipefail

[ $# -ge 1 ] || { echo "Usage : $0 <dossier> [proxy]"; exit 1; }
DEST=$1
PROXY=${2:-${PROXY:-}}
PARALLELE=${PARALLELE:-3}
MMPROJ=${MMPROJ:-0}
[[ $PARALLELE =~ ^[1-9][0-9]*$ ]] || { echo "PARALLELE est un nombre, au moins 1."; exit 1; }
command -v curl > /dev/null || { echo "curl est introuvable."; exit 1; }
PY=$(command -v python3 || true)
[ -n "$PY" ] || PY=/usr/libexec/platform-python
[ -x "$PY" ] || { echo "python3 est introuvable (il sert à faire de la table MXFP8 le fichier 8 sur 9)."; exit 1; }

DEPOT=unsloth/DeepSeek-V4.1-Flash-1214-GGUF
REVISION=d84dcdef7b153330554f89c54070152486b12b8f
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
D=$DEST/DeepSeek-V4.1-Flash-1214-GGUF
ETAT=$D/.etat
mkdir -p "$D/UD-Q4_K_XL" "$D/engram" "$ETAT"

U=UD-Q4_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL
HUIT=$D/$U-00008-of-00009.gguf
ENGRAM=engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file
TAILLE_ENGRAM=202758032592
# chemin dans le dépôt | taille en octets | SHA-256 | fichier ici
FICHIERS=(
    "$U-00001-of-00009.gguf|5782086|e2fde950acb6b31e84794cb4430c167704cd87d0205842b1820b52ac3e6026db|$D/$U-00001-of-00009.gguf"
    "$U-00002-of-00009.gguf|48129640000|f95d71216fe4f7be7cd1136da2ed6b191f630a85c8a304996a57fee0a7798a3b|$D/$U-00002-of-00009.gguf"
    "$U-00003-of-00009.gguf|48129640000|cfde8f1257371746882aa6c5607e7c43fa5533092ea997717c78942c9718c4f4|$D/$U-00003-of-00009.gguf"
    "$U-00004-of-00009.gguf|48129640000|b38e21a8410c3469bd4d6aa3945b053e9ff7b90def7585623974041b20609dfd|$D/$U-00004-of-00009.gguf"
    "$U-00005-of-00009.gguf|48129640000|f11db50070237bd026832b1fd09198599c48db827477623c2ddf7ce8b595eae3|$D/$U-00005-of-00009.gguf"
    "$U-00006-of-00009.gguf|48129640000|4bf43867d04eafd64811334ff93700c14735c817b872211c4e28d9507fb72163|$D/$U-00006-of-00009.gguf"
    "$U-00007-of-00009.gguf|48129640000|7ddf3f304582eded15d3e0a29fca9f0178f9ce05480278defd638c7ac86f2e19|$D/$U-00007-of-00009.gguf"
    "$U-00009-of-00009.gguf|9165923392|236422663bfd974e31a8819ff16aa132ab80a94ad3dba19aa9989380501222ce|$D/$U-00009-of-00009.gguf"
    "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf|7976914912|adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887|$D/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"
)
# la table MXFP8 : sauf si elle est déjà le fichier 8 (une course précédente l'y a mise après l'avoir vérifiée)
TAILLE_HUIT=$(stat -c %s "$HUIT" 2>/dev/null || echo 0)
if [ "$TAILLE_HUIT" = "$TAILLE_ENGRAM" ]; then
    echo "La table MXFP8 est déjà le fichier 8 sur 9."
elif [ "$TAILLE_HUIT" != 0 ]; then
    echo "$HUIT existe et n'est pas la table MXFP8 ($TAILLE_HUIT octets, elle en a $TAILLE_ENGRAM) : sans doute la table Q8_0."
    echo "Déplacez-le ou supprimez-le, puis relancez."
    exit 1
else
    FICHIERS+=("$ENGRAM|$TAILLE_ENGRAM|74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80|$D/$ENGRAM")
fi
[ "$MMPROJ" = 0 ] || FICHIERS+=("mmproj-F16.gguf|971004064|d3db8c80ef06a912622e9560d4a72e68f226a4c08e0c4779d475fbb001d7b24e|$DEST/mmproj-1214-F16.gguf")

CURL_PROXY=()
[ -z "$PROXY" ] || CURL_PROXY=(-x "$PROXY" --proxy-insecure)

# la place : ce qui reste à télécharger contre ce qui est libre
RESTE=0
TOTAL=0
for f in "${FICHIERS[@]}"; do
    IFS='|' read -r _ taille _ ici <<< "$f"
    deja=$(stat -c %s "$ici" 2>/dev/null || echo 0)
    TOTAL=$((TOTAL + taille))
    [ "$deja" -ge "$taille" ] || RESTE=$((RESTE + taille - deja))
done
LIBRE=$(df -P -B1 "$D" | awk 'NR == 2 { print $4 }')
echo "== $((TOTAL >> 30)) Gio en tout, $((RESTE >> 30)) Gio à télécharger, $((LIBRE >> 30)) Gio libres dans $DEST${PROXY:+, par $PROXY}"
[ "$RESTE" -le "$LIBRE" ] || { echo "Il n'y a pas la place."; exit 1; }

# un fichier : téléchargé (repris où il en était), puis son empreinte vérifiée ; le résultat dans $ETAT
telecharger() {
    local src=$1 taille=$2 sha=$3 ici=$4 nom essai=0 actuelle calcule
    nom=$(basename "$ici")
    rm -f "$ETAT/$nom.echec"
    mkdir -p "$(dirname "$ici")"
    while :; do
        actuelle=$(stat -c %s "$ici" 2>/dev/null || echo 0)
        [ "$actuelle" -ne "$taille" ] || break
        if [ "$actuelle" -gt "$taille" ]; then
            rm -f "$ici" "$ETAT/$nom.verifie"
        fi
        essai=$((essai + 1))
        if [ "$essai" -gt 30 ]; then
            echo "$nom : toujours incomplet après 30 essais" > "$ETAT/$nom.echec"
            return 1
        fi
        # -k : le certificat n'est pas vérifié (proxy transparent) ; l'empreinte l'est ensuite.
        # Un transfert qui reste sous 100 Kio/s pendant deux minutes est repris.
        curl -fsSL -k "${CURL_PROXY[@]}" -C - --speed-limit 102400 --speed-time 120 --connect-timeout 60 \
             -o "$ici" "https://huggingface.co/$DEPOT/resolve/$REVISION/$src" || sleep 30
    done
    # l'empreinte, une fois par fichier : l'état garde la taille et la date du fichier vérifié
    if [ "$(cat "$ETAT/$nom.verifie" 2>/dev/null || true)" != "$(stat -c '%s %Y' "$ici")" ]; then
        calcule=$(sha256sum "$ici" | cut -d' ' -f1)
        if [ "$calcule" != "$sha" ]; then
            rm -f "$ici"
            echo "$nom : empreinte fausse ($calcule), le fichier est supprimé : relancez le script" > "$ETAT/$nom.echec"
            return 1
        fi
        stat -c '%s %Y' "$ici" > "$ETAT/$nom.verifie"
    fi
    echo "   $nom : complet et vérifié"
}

avancement() {
    local fait=0 f taille ici
    for f in "${FICHIERS[@]}"; do
        IFS='|' read -r _ taille _ ici <<< "$f"
        fait=$((fait + $(stat -c %s "$ici" 2>/dev/null || echo 0)))
    done
    echo "   $(date +%H:%M) : $((fait >> 30)) Gio sur $((TOTAL >> 30))"
}

# Ctrl+C : les téléchargements en cours s'arrêtent aussi (tout le groupe de processus du script)
trap 'trap - INT TERM; echo ""; echo "== Arrêt demandé : relancez le script pour reprendre."; kill 0' INT TERM

echo "== Téléchargement, $PARALLELE fichiers à la fois"
for f in "${FICHIERS[@]}"; do
    IFS='|' read -r src taille sha ici <<< "$f"
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLELE" ]; do
        sleep 60
        avancement
    done
    telecharger "$src" "$taille" "$sha" "$ici" &
done
while [ -n "$(jobs -rp)" ]; do
    sleep 60
    avancement
done
wait || true

# chaque fichier doit être complet et vérifié, tel qu'il est maintenant
MANQUE=0
for f in "${FICHIERS[@]}"; do
    IFS='|' read -r _ _ _ ici <<< "$f"
    nom=$(basename "$ici")
    if [ ! -f "$ici" ] || [ "$(cat "$ETAT/$nom.verifie" 2>/dev/null || true)" != "$(stat -c '%s %Y' "$ici")" ]; then
        [ "$MANQUE" = 1 ] || echo "== Des fichiers manquent (relancez le script pour reprendre) :"
        echo "   $(cat "$ETAT/$nom.echec" 2>/dev/null || echo "$nom : incomplet")"
        MANQUE=1
    fi
done
[ "$MANQUE" = 0 ] || exit 1

# la table MXFP8 devient le fichier 8 sur 9 : split.no (compté depuis 0) et split.count de son en-tête
if [ -f "$D/$ENGRAM" ]; then
    echo "== La table MXFP8 devient le fichier 8 sur 9"
    "$PY" -I - "$D/$ENGRAM" 8 9 <<'EOF'
import struct, sys
path, idx, cnt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
want = ((b"split.no", idx - 1), (b"split.count", cnt))
def place(head, key):
    # la clé, sa longueur devant elle et son type (2 : entier de 16 bits) derrière, une seule fois dans l'en-tête
    motif = struct.pack("<Q", len(key)) + key + struct.pack("<I", 2)
    if head.count(motif) != 1:
        sys.exit("%s : la clé %s n'est pas dans l'en-tête, ou y est plusieurs fois" % (path, key.decode()))
    return head.index(motif) + len(motif)
with open(path, "r+b") as f:
    head = f.read(1 << 24)
    if head[:4] != b"GGUF":
        sys.exit(path + " n'est pas un fichier GGUF")
    for key, val in want:
        f.seek(place(head, key))
        f.write(struct.pack("<H", val))
    f.flush()
    f.seek(0)
    head = f.read(1 << 24)
    for key, val in want:
        pos = place(head, key)
        if struct.unpack("<H", head[pos:pos + 2])[0] != val:
            sys.exit("%s : %s ne vaut pas %d après l'écriture" % (path, key.decode(), val))
EOF
    mv "$D/$ENGRAM" "$HUIT"
    rm -f "$ETAT/$(basename "$ENGRAM").verifie"
fi

echo ""
echo "== Fini : $D"
echo "Ensuite, depuis le dossier de rhel8-b5427 (le résultat va dans $DEST, à côté de ceux de 1017) :"
echo "  ./llama-quantize --repack --keep-split $D/$U-00001-of-00009.gguf $DEST/DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-R8.gguf COPY"
echo "  ./llama-quantize --repack $D/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf $DEST/dspark-DeepSeek-V4.1-Flash-1214-Q8_0-R8.gguf Q8_0_R8"
echo "puis dans ~/.deepseek.conf :"
echo "  P=DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-R8"
echo "  DRAFT=dspark-DeepSeek-V4.1-Flash-1214-Q8_0-R8.gguf"
[ "$MMPROJ" = 0 ] || echo "  MMPROJ=mmproj-1214-F16.gguf"
echo "Le dossier $D peut être supprimé une fois les deux commandes faites."
