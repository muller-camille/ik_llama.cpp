#!/bin/bash
# Vérifie les points de reprise du serveur (« context checkpoints ») : les petits, qui laissent dans le
# contexte les lignes compressées de DeepSeek-V4.1 au lieu de les recopier, doivent donner exactement le
# même texte que les points de reprise entiers.
#
#   ./reprises.sh
#
# Le script lance son propre serveur, sur 127.0.0.1 et sur un autre port que le serveur habituel, avec le
# même modèle, en trois passes : une fois tel quel (petits points de reprise), une fois avec LLAMA_CKPT_FULL=1
# (points de reprise entiers, comme avant), et une fois les deux à la suite (voir plus bas). Il lui fait à
# chaque fois la même suite de requêtes, à température 0 :
#   1. un texte long puis une question, avec une réponse plus longue que les autres ;
#   2. le même texte et une autre question : le serveur revient à un point de reprise (avec ce modèle il
#      n'a pas d'autre moyen de revenir en arrière dans une conversation) ;
#   3. une autre conversation : la première part dans un fichier du cache, avec ses points de reprise ;
#   4. le texte et une troisième question : la conversation revient du fichier ;
#   5. les trois quarts du texte et une question : retour à un point de reprise venu du fichier ;
#   6. le quart du texte et une question : retour à un point de reprise plus ancien ;
#   7. la requête 2 de nouveau : le texte est relu depuis le quart.
# Dans la troisième passe, un serveur avec LLAMA_CKPT_FULL=1 fait les requêtes 1 à 3 et s'arrête : la
# première conversation est dans un fichier avec des points de reprise entiers, comme celles écrites avant
# rhel8-b5412. Un serveur tel quel fait ensuite les requêtes 4 à 7 sur le même cache : à la requête 4 il
# reprend la conversation du fichier et rend ses points de reprise petits, et les requêtes 5 et 6 reviennent
# à ces points de reprise rendus petits.
# Une quatrième passe fait les sept requêtes avec LLAMA_REPLAY_LAST=0 : sans cela, le serveur ne calcule les
# couches 21 à 39 que dans le dernier grand lot d'un prompt, et un point de reprise fait entre deux lots n'a pas
# leurs lignes ; il ne sert qu'à une requête qui a encore plus de 256 tokens à lire après lui. Les requêtes 2 et 4
# à 7 reviennent à de tels points.
# Les textes produits doivent être les mêmes dans tous les cas, requête par requête : le script compare leurs
# empreintes et le dit. Il donne aussi la taille des points de reprise et du fichier dans chaque cas, et
# combien de retours à un point de reprise ont eu lieu (s'il n'y en a eu aucun, l'essai ne prouve rien).
#
# Le serveur habituel peut rester en marche : l'essai se fait à côté, et les deux sont plus lents pendant
# ce temps (vingt minutes environ ; ESSAI=lots ne fait que la première et la quatrième passe, en dix minutes). Le résultat est écrit dans reprises-resultat.txt, dans le dossier
# où vous lancez le script : c'est ce fichier qu'il faut envoyer. Il ne contient ni nom de machine ni nom
# d'utilisateur.
#
#   ESSAI        tout (par défaut), ou lots : seulement les passes avec et sans les couches 21 à 39 dans chaque lot
#   CONTEXTE     tokens du texte long, 12000 par défaut
#   N_PREDICT    tokens des réponses courtes, 96 par défaut
#   N_LONG       tokens de la réponse de la requête 1, 400 par défaut
#   CTX, UBATCH  contexte et lots du serveur d'essai, 65536 et 2048 par défaut
#   T            threads, un par cœur physique par défaut
#   PORT_ESSAI   port du serveur d'essai, 8081 par défaut
#   MODEL, MIRROR  comme profil.sh
set -euo pipefail

# --- réglages --------------------------------------------------------------
ICI=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
MAISON=$(getent passwd "${SUDO_USER:-$(id -un)}" 2>/dev/null | cut -d: -f6 || true)
CONF=${DEEPSEEK_CONF:-${MAISON:-$HOME}/.deepseek.conf}
# les réglages de l'essai ne viennent pas de ~/.deepseek.conf : seules les variables du serveur (GGML_...)
# et les threads en sont repris, et le nom du modèle (M, sinon P), pour que l'essai calcule comme le serveur habituel
if [ -f "$CONF" ]; then
    while IFS='=' read -r nom valeur || [ -n "$nom" ]; do
        [[ $nom =~ ^(GGML_[A-Z0-9_]+|IQK_[A-Z0-9_]+|T|TB|M|P)$ ]] || continue
        [ -n "${!nom+x}" ] || export "$nom=$valeur"
    done < "$CONF"
fi
# la première passe est celle des petits points de reprise, quoi que dise l'environnement
unset LLAMA_CKPT_FULL LLAMA_REPLAY_LAST
ESSAI=${ESSAI:-tout}
case $ESSAI in tout|lots) ;; *) echo "ESSAI vaut tout ou lots."; exit 1 ;; esac
if [ $# -gt 0 ] && [ -d "$1" ]; then
    IK_DIR=$1
    shift
else
    IK_DIR=${IK_DIR:-$ICI}
fi
COEURS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
[ "$COEURS" -gt 0 ] 2>/dev/null || COEURS=$(nproc)
# le modèle que deepseek.sh charge : M, sinon P (~/.deepseek.conf), sinon celui de 1017, comme profil.sh
MODEL=${MODEL:-/mnt/ds0/${M:-${P:-DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8}}-00001-of-00009.gguf}
# la copie des poids pour l'autre socket : /mnt/ds1 si le modèle y est (deux copies), sinon aucune
if [ -z "${MIRROR+x}" ]; then
    MIRROR=/mnt/ds1
    [ -f "$MIRROR/$(basename "$MODEL")" ] || MIRROR=
fi
T=${T:-$COEURS}
CTX_ESSAI=${CTX_ESSAI:-65536}
UBATCH=${UBATCH:-2048}
CONTEXTE=${CONTEXTE:-12000}
N_PREDICT=${N_PREDICT:-96}
N_LONG=${N_LONG:-400}
PORT=${PORT_ESSAI:-8081}
API_KEY=essai          # clé du serveur que ce script lance pour lui seul, sur 127.0.0.1
OUT=$PWD/reprises-resultat.txt
LOG=/tmp/reprises-llama-$$.log
DOSSIER=/tmp/reprises-cache-$$
INVITE=/tmp/reprises-invite-$$.json

[ -x "$IK_DIR/llama-server" ] || { echo "llama-server introuvable dans $IK_DIR"; exit 1; }
[ -f "$MODEL" ] || { echo "Modèle introuvable : $MODEL (variables MODEL, ou M et P comme pour deepseek.sh). Sur /mnt/ds0 :"; ls /mnt/ds0/*-00001-of-00009.gguf 2>/dev/null || echo "  aucun modèle : lancez deepseek.sh une fois pour le charger"; exit 1; }
for n in "$CONTEXTE" "$N_PREDICT" "$N_LONG" "$CTX_ESSAI" "$UBATCH" "$T" "$PORT"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "CONTEXTE, N_PREDICT, N_LONG, CTX_ESSAI, UBATCH, T et PORT_ESSAI sont des nombres, au moins 1."; exit 1; }
done
[ $((CONTEXTE + N_LONG + 2000)) -le "$CTX_ESSAI" ] || { echo "CTX_ESSAI=$CTX_ESSAI est trop petit pour CONTEXTE=$CONTEXTE et N_LONG=$N_LONG."; exit 1; }
if curl -s -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    echo "Le port $PORT répond déjà : choisissez-en un autre (PORT_ESSAI=...)."
    exit 1
fi
IK_DIR=$(cd "$IK_DIR" && pwd)

PID=
arreter() {
    if [ -n "$PID" ]; then
        kill "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
        PID=
    fi
}
GARDER=0
finir() {
    arreter
    rm -f "$INVITE"
    # le journal du serveur d'essai reste quand quelque chose est à regarder
    if [ "$GARDER" = 1 ] && [ -f "$LOG" ]; then
        echo "Journal du dernier serveur d'essai : $LOG"
    else
        rm -f "$LOG"
    fi
    # le dossier du cache d'essai : celui que ce script a créé, et rien d'autre
    if [ -d "$DOSSIER" ]; then
        rm -f "$DOSSIER"/p-*.ikpc "$DOSSIER"/p-*.ikpc.tmp "$DOSSIER"/.lock
        rmdir "$DOSSIER" 2>/dev/null || true
    fi
}
trap finir EXIT
trap 'echo ""; echo "== Arrêt demandé."; exit 130' INT TERM

dire() { echo "$@" | tee -a "$OUT"; }

# remplir <tokens> : un texte d'à peu près cette longueur, en paragraphes numérotés (85 tokens environ chacun),
# déjà échappé pour JSON. Le même que celui de profil.sh.
remplir() {
    local n=$1 i=1
    while [ $((i*85)) -le "$n" ]; do
        printf 'Note %d. The archive of the city keeps the registers of the guilds, the maps of the river and the letters of the merchants who crossed the bridge every morning before the market opened. Each volume was copied by hand, checked against the older one and stored on the upper floor, away from the damp of the cellars.\\n\\n' "$i"
        i=$((i+1))
    done
}

SUJETS=("the history of Paris" "how a steam engine works" "the life of a honey bee")
TITRES=("The History of Paris" "How a Steam Engine Works" "The Life of a Honey Bee")

# demander <tokens de texte, ou 0> <sujet 0..2, ou -1 pour l'autre conversation> <tokens à produire> :
# envoie la requête et met le texte produit dans TEXTE
TEXTE=
demander() {
    local contexte=$1 s=$2 n=$3 rep
    {
        printf '{"prompt":"'
        if [ "$s" -lt 0 ]; then
            printf 'A recipe for a simple vegetable soup, step by step.\\n\\n1. '
        else
            [ "$contexte" -le 0 ] || remplir "$contexte"
            printf 'Write a long essay about %s.\\n\\n# %s\\n\\n' "${SUJETS[$s]}" "${TITRES[$s]}"
        fi
        printf '","n_predict":%d,"temperature":0,"cache_prompt":true}' "$n"
    } > "$INVITE"
    rep=$(curl -s "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" -H "Authorization: Bearer $API_KEY" \
            -d @"$INVITE" || true)
    TEXTE=$(echo "$rep" | grep -o '"content":"\(\\.\|[^"\\]\)*"' | head -1 | cut -c12- | sed 's/"$//' || true)
}

# les sept requêtes : tokens de texte, sujet (-1 : l'autre conversation), tokens à produire, ce qui en est dit
REQ_CONTEXTE=("$CONTEXTE" "$CONTEXTE" 0 "$CONTEXTE" "$((CONTEXTE*3/4))" "$((CONTEXTE/4))" "$CONTEXTE")
REQ_SUJET=(0 1 -1 2 0 1 1)
REQ_N=("$N_LONG" "$N_PREDICT" 16 "$N_PREDICT" "$N_PREDICT" "$N_PREDICT" "$N_PREDICT")
REQ_DIT=(" : le texte long et une réponse de $N_LONG tokens (la plus longue des sept)" "" " : une autre conversation"
         " : la première revient du fichier" "" "" " : le texte est relu")

# empreinte : celle du dernier texte, ou « pas de réponse »
empreinte() {
    if [ -n "$TEXTE" ]; then
        echo "$TEXTE" | md5sum | cut -c1-12
    else
        echo "pas-de-reponse"
    fi
}

# passe <nom> [VARIABLE=valeur] [première dernière] : lance le serveur, fait les requêtes (les sept, ou de la
# première à la dernière), ajoute leurs empreintes à EMPREINTES et met ce que le journal dit dans RETOURS,
# REFUS, TAILLE_POINT, TAILLE_FICHIER, RENDUS. Une passe qui commence à la requête 1 part d'un cache vide ;
# une autre garde le cache que la passe d'avant a laissé.
EMPREINTES=()
RETOURS=0
REFUS=0
TAILLE_POINT=-
TAILLE_FICHIER=-
RENDUS=
SANS_DECODEUR=0
N_PASSE=0
passe() {
    local nom=$1 var=${2:-} de=${3:-1} a=${4:-7} pret=0 i quoi=
    N_PASSE=$((N_PASSE + 1))
    local args=(-m "$MODEL" -t "$T" -c "$CTX_ESSAI" -cram 8000 -cram-dir "$DOSSIER" --jinja --swa-compress
                --api-key "$API_KEY" --host 127.0.0.1 --port "$PORT" -b "$((UBATCH > 2048 ? UBATCH : 2048))" -ub "$UBATCH")
    [ -z "$MIRROR" ] || args+=(--numa-mirror "$MIRROR")
    [ "$de" -eq 1 ] && [ "$a" -eq 7 ] || quoi=", requêtes $de à $a"
    dire ""
    dire "=== $nom${var:+ ($var)}$quoi"
    if [ "$de" -eq 1 ]; then
        EMPREINTES=()
        # un cache vide au début de chaque passe
        mkdir -p "$DOSSIER"
        chmod 700 "$DOSSIER"
        rm -f "$DOSSIER"/p-*.ikpc "$DOSSIER"/p-*.ikpc.tmp
    fi
    ( cd "$IK_DIR" && exec env $var numactl --interleave=all ./llama-server "${args[@]}" > "$LOG" 2>&1 ) &
    PID=$!
    echo "   serveur lancé (PID $PID), chargement..."
    for i in $(seq 1 300); do
        if ! kill -0 "$PID" 2>/dev/null; then
            dire "Le serveur s'est arrêté pendant le chargement. Fin du journal :"
            tail -5 "$LOG" | tee -a "$OUT"
            PID=
            GARDER=1
            return 1
        fi
        if curl -s "http://127.0.0.1:$PORT/health" -H "Authorization: Bearer $API_KEY" 2>/dev/null | grep -q '"status":"ok"'; then
            pret=1
            break
        fi
        sleep 2
    done
    if [ $pret -ne 1 ]; then
        dire "Le serveur ne répond pas après 10 minutes."
        arreter
        return 1
    fi

    i=$de
    while [ "$i" -le "$a" ]; do
        echo "   requête $i sur 7${REQ_DIT[$((i - 1))]}..."
        demander "${REQ_CONTEXTE[$((i - 1))]}" "${REQ_SUJET[$((i - 1))]}" "${REQ_N[$((i - 1))]}"
        EMPREINTES+=("$(empreinte)")
        [ "$i" -ne 2 ] || dire "requête 2, début du texte : $(echo "$TEXTE" | cut -c1-110)"
        i=$((i + 1))
    done
    # arrêté, le serveur écrit dans le cache la conversation qu'il a en cours
    arreter

    RETOURS=$(grep -c "restored context checkpoint" "$LOG" || true)
    # « prompt read in 6 batches, 4 of them without the decoder layers »
    SANS_DECODEUR=$(grep -o "[0-9]* of them without the decoder layers" "$LOG" | awk '{ n += $1 } END { print n + 0 }' || true)
    REFUS=$(grep -c -e "failed to restore context checkpoint" -e "dropping context checkpoint (" -e "was not restored" "$LOG" || true)
    TAILLE_POINT=$(grep -o "created context checkpoint.*size = [0-9.]* MiB" "$LOG" | grep -o "size = [0-9.]*" | cut -d' ' -f3 | sort -g | tail -1 || true)
    TAILLE_FICHIER=$(grep -o "written to .* checkpoints, [0-9.]* MiB" "$LOG" | grep -o "[0-9.]* MiB$" | cut -d' ' -f1 | sort -g | tail -1 || true)
    dire "retours à un point de reprise : $RETOURS ; refusés ou échoués : $REFUS ; lots lus sans les couches 21 à 39 : $SANS_DECODEUR"
    dire "plus gros point de reprise : ${TAILLE_POINT:--} Mio ; plus gros fichier du cache : ${TAILLE_FICHIER:--} Mio"
    dire "$(grep -c "read .* checkpoints from the file" "$LOG" || true) conversation(s) reprise(s) d'un fichier"
    # « written to <fichier> with 32 checkpoints, 594.257 MiB in 150.00 ms », « read 148.000 MiB and 32 checkpoints from the file in 40.00 ms »
    ECRITE=$(grep -o "checkpoints, [0-9.]* MiB in [0-9.]* ms" "$LOG" | cut -d' ' -f2- | sort -g | tail -1 || true)
    RELUE=$(grep -o "read [0-9.]* MiB and [0-9]* checkpoints from the file in [0-9.]* ms" "$LOG" | cut -d' ' -f2- | sort -g | tail -1 || true)
    dire "la plus grosse, mise de côté : ${ECRITE:--} ; reprise : ${RELUE:--}"
    # « 32 whole checkpoints made small: 1500.000 MiB instead of 9000.000 MiB, in 3000.00 ms (0 stay whole) »
    RENDUS=$(grep -o "[0-9]* whole checkpoints made small: .*" "$LOG" | head -1 || true)
    [ -z "$RENDUS" ] || dire "points de reprise entiers rendus petits à la reprise du fichier : $RENDUS"
    if [ "$REFUS" -gt 0 ]; then
        GARDER=1
        cp "$LOG" "$LOG.$N_PASSE" 2>/dev/null || true
        dire "lignes du journal (copie : $LOG.$N_PASSE) :"
        grep -e "failed to restore context checkpoint" -e "dropping context checkpoint (" -e "was not restored" -e "error loading sequence state" "$LOG" | cut -c1-220 | head -8 | tee -a "$OUT"
    fi
    dire "empreintes des sept textes : ${EMPREINTES[*]}"
}

# --- l'essai ---------------------------------------------------------------
: > "$OUT"
dire "reprises.sh, $(date '+%Y-%m-%d %H:%M')"
dire "version : $("$IK_DIR/llama-server" --version 2>&1 | head -1)"
dire "$T threads, contexte $CTX_ESSAI, lots de $UBATCH, texte long de $CONTEXTE tokens environ, réponses de $N_PREDICT tokens ($N_LONG pour la première)"
if pgrep -x llama-server > /dev/null; then
    echo "Un llama-server tourne déjà : l'essai se fait à côté, sur le port $PORT. Les deux sont plus lents pendant ce temps."
fi

passe "petits points de reprise" || { dire "L'essai n'a pas pu se faire."; exit 1; }
PETITS=("${EMPREINTES[@]}")
PETITS_RETOURS=$RETOURS
PETITS_REFUS=$REFUS
PETITS_POINT=${TAILLE_POINT:--}
PETITS_FICHIER=${TAILLE_FICHIER:--}
PETITS_SANS=$SANS_DECODEUR

passe "couches 21 à 39 dans chaque lot" LLAMA_REPLAY_LAST=0 || { dire "L'essai n'a pas pu se faire."; exit 1; }
dire ""
dire "=== couches 21 à 39 : au dernier grand lot seulement, ou dans chaque lot"
dire "requête   au dernier     dans chaque"
LOTS_DIFFERENTS=0
LOTS_MANQUANTS=0
for i in 0 1 2 3 4 5 6; do
    a=${PETITS[$i]:-pas-de-reponse}
    b=${EMPREINTES[$i]:-pas-de-reponse}
    marque=""
    if [ "$a" = pas-de-reponse ] || [ "$b" = pas-de-reponse ]; then
        LOTS_MANQUANTS=$((LOTS_MANQUANTS + 1))
        marque="  <- pas de réponse"
    elif [ "$a" != "$b" ]; then
        LOTS_DIFFERENTS=$((LOTS_DIFFERENTS + 1))
        marque="  <- différents"
    fi
    dire "$(printf '%7d   %-13s  %-13s%s' "$((i + 1))" "$a" "$b" "$marque")"
done
if [ "$LOTS_MANQUANTS" -gt 0 ]; then
    dire "LOTS : $LOTS_MANQUANTS requête(s) sans réponse, l'essai est à refaire."
elif [ "$PETITS_SANS" -eq 0 ] || [ "$PETITS_RETOURS" -eq 0 ]; then
    dire "LOTS : aucun lot n'a été lu sans les couches 21 à 39, ou aucun retour à un point de reprise n'a eu lieu : l'essai ne prouve rien."
elif [ "$SANS_DECODEUR" -ne 0 ]; then
    dire "LOTS : LLAMA_REPLAY_LAST=0 n'a pas été suivi par ce llama-server, l'essai ne prouve rien."
elif [ "$LOTS_DIFFERENTS" -eq 0 ] && [ "$PETITS_REFUS" -eq 0 ]; then
    dire "LOTS : les mêmes textes, avec $PETITS_SANS lots lus sans les couches 21 à 39 et $PETITS_RETOURS retours à un point de reprise."
elif [ "$LOTS_DIFFERENTS" -eq 0 ]; then
    dire "LOTS : les mêmes textes, mais $PETITS_REFUS point(s) de reprise refusé(s) : à regarder."
else
    dire "LOTS : $LOTS_DIFFERENTS texte(s) différent(s) : à signaler. LLAMA_REPLAY_LAST=0 dans ~/.deepseek.conf calcule ces couches dans chaque lot, comme avant."
fi
if [ "$ESSAI" = lots ]; then
    echo ""
    echo "Résultat dans $OUT"
    exit 0
fi

passe "points de reprise entiers" LLAMA_CKPT_FULL=1 || { dire "L'essai n'a pas pu se faire."; exit 1; }
ENTIERS=("${EMPREINTES[@]}")
ENTIERS_RETOURS=$RETOURS
ENTIERS_POINT=${TAILLE_POINT:--}
ENTIERS_FICHIER=${TAILLE_FICHIER:--}

passe "points de reprise entiers, puis rendus petits" LLAMA_CKPT_FULL=1 1 3 || { dire "L'essai n'a pas pu se faire."; exit 1; }
passe "points de reprise entiers, puis rendus petits" "" 4 7 || { dire "L'essai n'a pas pu se faire."; exit 1; }
RENDUS_EMPREINTES=("${EMPREINTES[@]}")
RENDUS_RETOURS=$RETOURS
RENDUS_REFUS=$REFUS
RENDUS_FICHIER=${TAILLE_FICHIER:--}
N_RENDUS=$(echo "$RENDUS" | grep -o "^[0-9]*" || true)

dire ""
dire "=== résultat"
dire "requête   petits         entiers        rendus petits"
DIFFERENTS=0
MANQUANTS=0
RENDUS_DIFFERENTS=0
for i in 0 1 2 3 4 5 6; do
    a=${PETITS[$i]:-pas-de-reponse}
    b=${ENTIERS[$i]:-pas-de-reponse}
    c=${RENDUS_EMPREINTES[$i]:-pas-de-reponse}
    marque=""
    if [ "$a" = pas-de-reponse ] || [ "$b" = pas-de-reponse ] || [ "$c" = pas-de-reponse ]; then
        MANQUANTS=$((MANQUANTS + 1))
        marque="  <- pas de réponse"
    else
        if [ "$a" != "$b" ]; then
            DIFFERENTS=$((DIFFERENTS + 1))
            marque="  <- différents"
        fi
        if [ "$c" != "$b" ]; then
            RENDUS_DIFFERENTS=$((RENDUS_DIFFERENTS + 1))
            marque="  <- différents"
        fi
    fi
    dire "$(printf '%7d   %-13s  %-13s  %-13s%s' "$((i + 1))" "$a" "$b" "$c" "$marque")"
done
dire ""
dire "taille du plus gros point de reprise : $PETITS_POINT Mio (petits), $ENTIERS_POINT Mio (entiers)"
dire "taille du plus gros fichier du cache : $PETITS_FICHIER Mio (petits), $ENTIERS_FICHIER Mio (entiers), $RENDUS_FICHIER Mio (rendus petits, à l'arrêt du serveur)"
if [ "${PETITS[1]:-x}" != "${PETITS[6]:-y}" ]; then
    dire "note : les requêtes 2 et 7 (la même question, après un retour puis après une relecture) n'ont pas donné le même texte avec les petits points de reprise."
    if [ "${ENTIERS[1]:-x}" != "${ENTIERS[6]:-y}" ]; then
        dire "       Avec les points entiers non plus : c'est la relecture par d'autres lots qui change un arrondi, pas les points de reprise."
    else
        dire "       Avec les points entiers elles donnent le même : à signaler."
    fi
fi
dire ""
if [ "$MANQUANTS" -gt 0 ]; then
    dire "CONCLUSION : $MANQUANTS requête(s) sans réponse, l'essai est à refaire."
elif [ "$PETITS_RETOURS" -eq 0 ] || [ "$ENTIERS_RETOURS" -eq 0 ]; then
    dire "CONCLUSION : aucun retour à un point de reprise n'a eu lieu, l'essai ne prouve rien."
elif [ "$DIFFERENTS" -eq 0 ] && [ "$PETITS_REFUS" -eq 0 ]; then
    dire "CONCLUSION : les mêmes textes dans les deux cas, après $PETITS_RETOURS retours à un petit point de reprise."
elif [ "$DIFFERENTS" -eq 0 ]; then
    dire "CONCLUSION : les mêmes textes dans les deux cas, mais $PETITS_REFUS petit(s) point(s) de reprise refusé(s) : à regarder."
else
    dire "CONCLUSION : $DIFFERENTS texte(s) différent(s) entre les deux cas. Les petits points de reprise ne sont pas à utiliser : LLAMA_CKPT_FULL=1 dans ~/.deepseek.conf les coupe."
fi
if [ "$MANQUANTS" -gt 0 ]; then
    :
elif [ -z "$N_RENDUS" ] || [ "$N_RENDUS" -eq 0 ]; then
    dire "RENDUS PETITS : aucun point de reprise entier n'a été rendu petit à la reprise du fichier ; ce llama-server ne le fait pas (avant rhel8-b5423), ou aucun ne convenait."
elif [ "$RENDUS_RETOURS" -eq 0 ]; then
    dire "RENDUS PETITS : $N_RENDUS points de reprise rendus petits, mais aucun retour à un point de reprise ensuite : l'essai ne prouve rien."
elif [ "$RENDUS_DIFFERENTS" -eq 0 ] && [ "$RENDUS_REFUS" -eq 0 ]; then
    dire "RENDUS PETITS : les mêmes textes qu'avec les points entiers, avec $N_RENDUS points de reprise entiers rendus petits à la reprise du fichier et $RENDUS_RETOURS retours ensuite."
elif [ "$RENDUS_DIFFERENTS" -eq 0 ]; then
    dire "RENDUS PETITS : les mêmes textes qu'avec les points entiers, mais $RENDUS_REFUS refus après la reprise du fichier : à regarder."
else
    dire "RENDUS PETITS : $RENDUS_DIFFERENTS texte(s) différent(s) de ceux des points entiers : à signaler. LLAMA_CKPT_FULL=1 dans ~/.deepseek.conf coupe les petits points de reprise et le fait de les rendre petits."
fi
echo ""
echo "Résultat dans $OUT"
