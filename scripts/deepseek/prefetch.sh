#!/bin/bash
# Les lectures d'avance que le processeur fait de lui-même (« hardware prefetchers ») : ce qu'il y a, et si le modèle va
# plus vite sans l'une d'elles, ou avec celle du cache L3, qu'Intel laisse éteinte depuis les Xeon de 4e génération.
#
#   sudo ./prefetch.sh                       dit ce qui est allumé, ne change rien
#   sudo ./prefetch.sh essai [NOM=valeur...] lance profil.sh avec chaque réglage, puis remet tout comme avant
#
# Un essai change deux registres de chaque processeur (0x1a4, bits 0 à 3, et 0x6d, bit 42), pour toute la machine. Rien n'est
# gardé : le script remet les valeurs d'origine quand il finit ou qu'on l'arrête (Ctrl+C), et un redémarrage aussi. Il ne
# marche que sur les Xeon de 4e et 5e génération (Sapphire Rapids, Emerald Rapids), relit ce qu'il a écrit, et s'arrête si
# le processeur ne l'a pas pris. Si Secure Boot ou le noyau interdit d'écrire ces registres, il le dit ; il reste le BIOS.
# Le texte produit est le même dans tous les cas : seule la vitesse change.
#
# Les NOM=valeur vont à profil.sh, qui tourne sous votre compte, comme d'habitude : arrêtez d'abord le serveur. Chaque
# réglage donne un fichier profil-prefetch-<réglage>.txt dans le dossier d'où vous lancez le script, et un résumé à la fin.
#
#   REGLAGES   ceux à essayer ; par défaut "origine sans-L2 sans-L2-voisine sans-L1 sans-L1-IP avec-L3 origine" : l'origine
#              deux fois, au début et à la fin, pour voir de combien deux passes pareilles diffèrent
set -euo pipefail

ICI=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REGLAGES=${REGLAGES:-origine sans-L2 sans-L2-voisine sans-L1 sans-L1-IP avec-L3 origine}
L1_L2=$((0x1a4)); L3=$((0x6d)); BIT_L3=$((1 << 42))

[ "$(id -u)" -eq 0 ] || { echo "Il faut les droits de root pour lire ces registres : sudo ./prefetch.sh"; exit 1; }
champ() { awk -F': *' -v nom="$1" '$1 ~ "^" nom "[ \t]*$" { print $2; exit }' /proc/cpuinfo; }
if [ "$(champ vendor_id)" != GenuineIntel ] || [ "$(champ 'cpu family')" != 6 ]; then echo "Pas un Xeon de 4e ou 5e génération : rien n'est lu ni changé."; exit 1; fi
case $(champ model) in 143|207) ;; *) echo "Pas un Xeon de 4e ou 5e génération (modèle $(champ model)) : rien n'est lu ni changé."; exit 1 ;; esac
[ -e /dev/cpu/0/msr ] || modprobe msr 2>/dev/null || true
[ -e /dev/cpu/0/msr ] || { echo "/dev/cpu/0/msr manque : le module msr du noyau ne se charge pas."; exit 1; }

# lire <cpu> <registre> ; ecrire <cpu> <registre> <valeur>
lire() {
    local v
    v=$(dd if="/dev/cpu/$1/msr" bs=8 count=1 skip="$2" iflag=skip_bytes 2>/dev/null | od -An -td8 | tr -d ' \n') || true
    [ -n "$v" ] || { echo "Le registre $(printf '0x%x' "$2") du processeur $1 ne se lit pas." >&2; return 1; }
    echo "$v"
}
ecrire() {
    local octets= i
    for i in 0 1 2 3 4 5 6 7; do octets+=$(printf '\\x%02x' $((($3 >> (8*i)) & 255))); done
    printf "$octets" | dd of="/dev/cpu/$1/msr" bs=8 count=1 seek="$2" oflag=seek_bytes conv=notrunc 2>/dev/null &&
        [ "$(lire "$1" "$2")" = "$3" ] || { echo "Le registre $(printf '0x%x' "$2") du processeur $1 n'a pas pris la valeur (Secure Boot, ou le noyau l'interdit)." >&2; return 1; }
}
dit() { if [ "$1" -eq 0 ]; then echo allumée; else echo éteinte; fi; }
etat() {
    local a b
    a=$(lire 0 $L1_L2); b=$(lire 0 $L3)
    echo "cache L2, la suite d'une lecture (sans-L2)          : $(dit $((a & 1)))"
    echo "cache L2, la ligne voisine (sans-L2-voisine)        : $(dit $((a & 2)))"
    echo "cache L1, la ligne suivante (sans-L1)               : $(dit $((a & 4)))"
    echo "cache L1, d'après l'instruction qui lit (sans-L1-IP) : $(dit $((a & 8)))"
    echo "cache L3 (avec-L3)                                  : $(dit $((b & BIT_L3)))"
}

CPUS=$(ls -d /dev/cpu/[0-9]*/msr | cut -d/ -f4 | sort -n)
if [ $# -eq 0 ]; then
    etat
    exit 0
fi
[ "$1" = essai ] || { echo "sudo ./prefetch.sh, ou sudo ./prefetch.sh essai [NOM=valeur...]"; exit 1; }
shift
for v in "$@"; do [[ $v =~ ^[A-Z][A-Z0-9_]*= ]] || { echo "$v n'est pas un réglage de la forme NOM=valeur."; exit 1; }; done
for r in $REGLAGES; do
    case $r in origine|sans-L2|sans-L2-voisine|sans-L1|sans-L1-IP|avec-L3) ;; *) echo "REGLAGES : $r n'existe pas."; exit 1 ;; esac
done
COMPTE=${SUDO_USER:-}
[ -n "$COMPTE" ] && [ "$COMPTE" != root ] || { echo "Lancez ce script avec sudo depuis votre compte : profil.sh ne doit pas tourner en root."; exit 1; }
[ -x "$ICI/profil.sh" ] || { echo "profil.sh introuvable dans $ICI"; exit 1; }

# les valeurs d'origine de chaque processeur, avant de rien changer
declare -A AVANT_L12 AVANT_L3
for c in $CPUS; do AVANT_L12[$c]=$(lire "$c" $L1_L2); AVANT_L3[$c]=$(lire "$c" $L3); done
remettre() {
    local c rate=0
    for c in $CPUS; do
        ecrire "$c" $L1_L2 "${AVANT_L12[$c]}" || rate=1
        ecrire "$c" $L3 "${AVANT_L3[$c]}" || rate=1
    done
    [ $rate = 0 ] && echo "== les réglages d'origine sont remis" || echo "== ATTENTION : des processeurs n'ont pas repris leur réglage d'origine ; un redémarrage le remet"
}
trap remettre EXIT
trap 'exit 130' INT TERM HUP

regler() {
    local c bits=0 l3=0
    case $1 in
        sans-L2)         bits=1 ;;
        sans-L2-voisine) bits=2 ;;
        sans-L1)         bits=4 ;;
        sans-L1-IP)      bits=8 ;;
        avec-L3)         l3=1 ;;
    esac
    for c in $CPUS; do
        ecrire "$c" $L1_L2 $((AVANT_L12[$c] | bits))
        if [ $l3 = 1 ]; then ecrire "$c" $L3 $((AVANT_L3[$c] & ~BIT_L3)); else ecrire "$c" $L3 "${AVANT_L3[$c]}"; fi
    done
}

N=0
RESUMES=()
for r in $REGLAGES; do
    N=$((N + 1))
    # le même réglage une deuxième fois : un autre fichier
    nom=$r
    for fait in ${RESUMES[@]+"${RESUMES[@]}"}; do [ "$fait" != "$r" ] || nom=$r-$N; done
    echo
    echo "== réglage $N : $r"
    regler "$r"
    etat
    # un seul réglage par lancement : profil.sh ne mesure que ses passes de référence
    sudo -u "$COMPTE" -H env "$@" VARS= "$ICI/profil.sh"
    sudo -u "$COMPTE" mv -f "$PWD/profil-resultat.txt" "$PWD/profil-prefetch-$nom.txt"
    RESUMES+=("$nom")
done
echo
echo "== lecture et sortie de chaque réglage, en tokens/s (voir le résumé de profil.sh)"
for nom in "${RESUMES[@]}"; do
    awk -v nom="$nom" '/^=== résumé/ { dedans = 1 } dedans && /^ *threads /  && !vu { vu = 1; next } dedans && vu && /^ *[0-9]/ { printf "%-20s %s\n", nom, $0 } /^$/ && vu { exit }' \
        "$PWD/profil-prefetch-$nom.txt"
done
