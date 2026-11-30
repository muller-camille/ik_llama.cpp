#!/bin/bash
# Recharge DeepSeek-V4.1 (fichiers convertis + drafter) en RAM depuis le dossier NFS, une copie des poids
# par socket. À lancer en root après un redémarrage : sudo ./charger-deepseek.sh
#
# Réglages, dans ~/.deepseek.conf ou en variables : NFS (dossier des fichiers, obligatoire), P (préfixe du
# modèle), DRAFT (fichier du drafter dans NFS, vide = aucun ; par défaut le drafter converti ...-Q8_0-R8.gguf
# s'il est dans NFS, sinon l'original), COPIES (copies des poids : 2 sur une machine à deux nœuds de mémoire ou
# plus, 1 sinon ; COPIES=1 n'en charge qu'une). deepseek.sh fait le même chargement, et vérifie d'abord que
# tout tient en mémoire.
set -euo pipefail

# --- réglages --------------------------------------------------------------
# Ce qui est propre à la machine (NFS, API_KEY, HOST...) se lit dans ~/.deepseek.conf, une ligne NOM=valeur
# par réglage, sans guillemets. Une variable d'environnement passe avant ce fichier.
ICI=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
MAISON=$(getent passwd "${SUDO_USER:-$(id -un)}" 2>/dev/null | cut -d: -f6 || true)
CONF=${DEEPSEEK_CONF:-${MAISON:-$HOME}/.deepseek.conf}
if [ -f "$CONF" ]; then
    while IFS='=' read -r nom valeur || [ -n "$nom" ]; do
        [[ $nom =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        [ -n "${!nom+x}" ] || export "$nom=$valeur"
    done < "$CONF"
fi
# un dossier ik_llama en premier argument, sinon celui où se trouve ce script
if [ $# -gt 0 ] && [ -d "$1" ]; then
    IK_DIR=$1
    shift
else
    IK_DIR=${IK_DIR:-$ICI}
fi
# un réglage IK_DIR (variable ou ~/.deepseek.conf) fait travailler ce script avec une autre version que la sienne
if [ "$(cd "$IK_DIR" 2>/dev/null && pwd -P)" != "$(cd "$ICI" && pwd -P)" ]; then
    echo "== ATTENTION : les outils utilisés sont ceux de $IK_DIR, pas ceux du dossier de ce script ($ICI)"
fi
# un thread par cœur physique
COEURS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
[ "$COEURS" -gt 0 ] 2>/dev/null || COEURS=$(nproc)
NFS=${NFS:?"Indiquez le dossier des fichiers convertis : NFS=... dans ~/.deepseek.conf ou devant la commande"}
P=${P:-DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8}
# le drafter : sa conversion (llama-quantize --repack ... Q8_0_R8) si elle est dans NFS, sinon l'original
if [ -z "${DRAFT+x}" ]; then
    DRAFT=dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
    [ ! -f "$NFS/${DRAFT%.gguf}-R8.gguf" ] || DRAFT=${DRAFT%.gguf}-R8.gguf
fi

NOEUDS=$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l || true)
[ "$NOEUDS" -gt 0 ] 2>/dev/null || NOEUDS=1
if [ -z "${COPIES:-}" ]; then
    if [ "$NOEUDS" -ge 2 ]; then COPIES=2; else COPIES=1; fi
fi
case $COPIES in
    1) ;;
    2) [ "$NOEUDS" -ge 2 ] || { echo "COPIES=2 demande deux nœuds de mémoire, cette machine en a $NOEUDS."; exit 1; } ;;
    *) echo "COPIES vaut 1 ou 2."; exit 1 ;;
esac

[ "$(id -u)" -eq 0 ] || { echo "À lancer en root (sudo)."; exit 1; }
for f in "$NFS/$P-00001-of-00009.gguf" "$NFS/$P-00008-of-00009.gguf" ${DRAFT:+"$NFS/$DRAFT"}; do
    [ -f "$f" ] || { echo "Fichier introuvable : $f (le NFS est-il monté ?)"; exit 1; }
done

# monter <dossier> <options> : ne monte que si rien n'est déjà monté à cet endroit
monter() {
    mkdir -p "$1"
    if mountpoint -q "$1"; then
        echo "$1 est déjà monté, je le garde tel quel."
    else
        mount -t tmpfs -o "$2" tmpfs "$1"
    fi
}
monter /mnt/ramdisk size=200G,huge=always,mpol=interleave
if [ "$COPIES" = 2 ]; then
    monter /mnt/ds0 size=300G,huge=always,mpol=bind:0
    monter /mnt/ds1 size=300G,huge=always,mpol=bind:1
else
    monter /mnt/ds0 size=300G,huge=always,mpol=interleave
fi
mkdir -p /mnt/ramdisk/model

echo "== Poids et drafter vers le socket 0"
rsync -a --size-only --inplace --info=progress2 "$NFS"/$P-0000[1-79]-of-00009.gguf ${DRAFT:+"$NFS/$DRAFT"} /mnt/ds0/
if [ "$COPIES" = 2 ]; then
    echo "== Copie vers le socket 1"
    rsync -a --size-only --inplace --info=progress2 /mnt/ds0/$P-0000[1-79]-of-00009.gguf ${DRAFT:+"/mnt/ds0/$DRAFT"} /mnt/ds1/
fi
echo "== Table engram"
rsync -a --size-only --inplace --info=progress2 "$NFS/$P-00008-of-00009.gguf" /mnt/ramdisk/model/
ln -sfn "/mnt/ramdisk/model/$P-00008-of-00009.gguf" "/mnt/ds0/$P-00008-of-00009.gguf"

sync
echo 3 > /proc/sys/vm/drop_caches
echo "== Terminé. Mémoire partagée par socket :"
grep -H "Shmem:" /sys/devices/system/node/node*/meminfo
free -g
