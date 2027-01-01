#!/bin/bash
# Combien de fois le modèle récrit un passage qui est déjà dans la conversation, et quelle valeur de PASSAGES_MIN le
# trouverait le mieux : llama-passages relit les conversations que le serveur garde dans CACHE_DIR et compte ce que
# chaque réglage aurait proposé. Le modèle ne tourne pas, rien n'est écrit, et aucun texte n'est affiché : des nombres.
#
#   ./passages.sh
#
# Le serveur peut rester en marche. CACHE_DIR et le modèle (M, sinon P) viennent de ~/.deepseek.conf ; du modèle, seuls
# les noms des tokens sont lus.
#
#   CACHE_DIR    où sont les conversations
#   MODEL        le modèle, comme profil.sh
#   d'autres options vont à llama-passages : --step, les tokens d'un pas du drafter (2.33), et --ms-token, la durée d'un
#   token (31.7 ms)
set -euo pipefail

ICI=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
MAISON=$(getent passwd "${SUDO_USER:-$(id -un)}" 2>/dev/null | cut -d: -f6 || true)
CONF=${DEEPSEEK_CONF:-${MAISON:-$HOME}/.deepseek.conf}
if [ -f "$CONF" ]; then
    while IFS='=' read -r nom valeur || [ -n "$nom" ]; do
        [[ $nom =~ ^(CACHE_DIR|M|P)$ ]] || continue
        [ -n "${!nom+x}" ] || export "$nom=$valeur"
    done < "$CONF"
fi
IK_DIR=${IK_DIR:-$ICI}
MODEL=${MODEL:-/mnt/ds0/${M:-${P:-DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8}}-00001-of-00009.gguf}
[ -x "$IK_DIR/llama-passages" ] || { echo "llama-passages introuvable dans $IK_DIR"; exit 1; }
[ -n "${CACHE_DIR:-}" ] || { echo "CACHE_DIR est vide : le serveur ne garde ses conversations que dans sa mémoire."; exit 1; }
[ -d "$CACHE_DIR" ] || { echo "Dossier introuvable : $CACHE_DIR"; exit 1; }
[ -f "$MODEL" ] || { echo "Modèle introuvable : $MODEL (variables MODEL, ou M et P comme pour deepseek.sh)"; exit 1; }
exec "$IK_DIR/llama-passages" -m "$MODEL" "$@" "$CACHE_DIR"
