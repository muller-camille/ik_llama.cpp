#!/bin/bash
# DeepSeek-V4.1 : recharge le modèle en RAM depuis le dossier NFS si nécessaire, puis lance le serveur.
# À lancer avec votre compte habituel, pas en root :   ./deepseek.sh
# Le script n'utilise sudo que pour les montages et le vidage du cache.
#
# Réglages, dans ~/.deepseek.conf ou en variables :
#   NFS      dossier des fichiers convertis et du drafter (obligatoire)
#   API_KEY  clé demandée aux clients (obligatoire si HOST n'est pas 127.0.0.1)
#   HOST     127.0.0.1 par défaut (cette machine seulement) ; 0.0.0.0 = toutes les interfaces réseau
#   PORT     8080
#   P        préfixe du modèle à charger, DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8 par défaut
#   M        préfixe du modèle à lancer, P par défaut ; ...-R8Q6 pour le modèle de recompresser.sh
#   COPIES   copies des poids en RAM : 2 par défaut sur une machine à deux nœuds de mémoire ou plus (une par
#            socket, chaque thread lit celle de son socket), 1 sur une machine à un seul nœud. COPIES=1 n'en
#            charge qu'une sur une machine à deux sockets, répartie sur les deux : il faut alors 277 Gio de
#            moins, et la vitesse n'est plus celle qui a été mesurée. Avec ce modèle : 277 Gio par copie,
#            plus 189 Gio pour la table engram, qui n'est chargée qu'une fois, et le drafter.
#            COPIES=shard (deux nœuds) : les experts, l'essentiel de ces 277 Gio, ne sont plus qu'une fois en
#            mémoire. Chaque socket en garde la moitié des lignes, dans son RAM disk, et ne calcule qu'elles
#            (option --numa-shard du serveur) ; le reste des poids est copié sur les deux, comme avec COPIES=2.
#            llama-numa-split découpe les fichiers depuis NFS la première fois (et après un changement du
#            modèle), puis le script les reprend tels quels. Revenir à COPIES=2 recopie les fichiers entiers.
#            Pas encore mesuré : ni la vitesse, ni la mémoire gagnée (llama-numa-split l'affiche).
#   RESERVE  mémoire en Gio à laisser libre après le chargement, pour le serveur et le système : 16 par
#            défaut. Le script compte ce qui reste à charger et s'arrête avant de commencer si cela ne
#            tient pas dans la mémoire disponible moins cette réserve (FORCER=1 charge quand même). Le
#            serveur lui-même occupe davantage quand CTX est grand et que les conversations sont longues.
#   DRAFT    fichier du drafter dans NFS, vide = sans drafter ; par défaut dspark-...-Q8_0-R8.gguf s'il y
#            est (le drafter converti, lu plus vite), sinon dspark-...-Q8_0.gguf
#   SPEC     réglage du drafter, dspark:n_max=4 par défaut : 4 tokens au plus par brouillon, coupé au premier
#            token dont le drafter est sûr à moins de 75 % (p_min). Mesuré avec rhel8-b5399 sur cinq sujets :
#            30,4 tokens/s ; p_min=0.5, 0.3 ou 0 donnent 30,8, 30,1 et 30,6, n_max=5 30,1 (p_min=0.3) et 28,8
#            (p_min=0). Aucun n'est plus rapide : un pas donne plus de tokens et dure d'autant plus longtemps.
#            Avec 1214 et son drafter (rhel8-b5450) : 26,4 ; p_min=0.5, 0.3 ou 0 donnent 26,6, 26,7 et 23,9.
#   PASSAGES  0 par défaut. PASSAGES=15 : quand le modèle récrit un passage qui est déjà dans la conversation (un
#            fichier renvoyé avec quelques lignes changées, un nom, un chemin, le résultat d'un outil), le serveur le
#            retrouve et propose la suite, 7, 11 ou 15 tokens d'un coup, à la place du drafter ; partout ailleurs le
#            drafter propose, comme avant. Le modèle vérifie toujours chaque token, comme ceux du drafter. Le texte
#            peut différer de quelques mots, comme entre une réponse avec et sans drafter : d'autres tokens sont
#            calculés ensemble, et leurs arrondis changent. Un nombre plus petit : pas plus de tokens que cela. Sert
#            aussi sans drafter. Mesuré avec rhel8-b5504 sur des fichiers récrits avec un nom changé : 87 tokens/s au lieu
#            de 55, et la même vitesse qu'avant là où rien ne se répète.
#   PASSAGES_MIN  12 par défaut : combien de tokens de suite doivent se retrouver dans la conversation pour que PASSAGES
#            propose la suite. Moins, et un passage est proposé plus souvent et plus tôt, mais se trompe plus souvent.
#            ./passages.sh dit, d'après vos conversations, ce que chaque valeur aurait donné.
#   MMPROJ   fichier de l'encodeur d'images dans NFS, vide par défaut : le modèle ne lit alors que du
#            texte, et le serveur refuse une image (« image input is not supported »). DeepSeek-V4.1-Flash
#            lit les images avec son encodeur, un fichier à part du dépôt du modèle : mmproj-F16.gguf
#            (926 Mio), à mettre tel quel dans NFS, sans conversion. Avec MMPROJ=mmproj-F16.gguf le script
#            le copie en RAM avec les poids et le serveur le charge (option --mmproj), à partir de
#            rhel8-b5408 : avant, il refusait ce fichier (« unknown projector type »). Pas encore essayé
#            sur ce serveur, ni mesuré. D'après le code du serveur, le drafter reste en service. Les
#            conversations sans image gardées dans CACHE_DIR sont reprises avec ou sans l'encodeur
#            (rhel8-b5410) ; celles qui contiennent des images, seulement avec l'encodeur qui les a lues.
#   T        threads. Par défaut un par cœur physique, avec ou sans drafter : c'est ce que profil.sh a mesuré
#            de plus rapide sur 2 x 16 cœurs à hyperthreading (rhel8-b5379, moyenne de cinq sujets). Sans
#            drafter, 22,9 tokens/s à 32 threads contre 21,5 à 64 ; avec, 29,6 contre 28,3, et après un prompt
#            de 12 600 tokens 24,2 contre 23,6 : un pas du drafter dure 80 ms à 32 threads et 83 à 64. Le
#            prompt se lit à la même vitesse (361 et 358 tokens/s). Avec le drafter le résultat tient au
#            texte : sur le sujet des mesures précédentes, 64 threads restent devant (31,5 contre 29,8, et
#            33,4 contre 30,9 avec rhel8-b5371), sur trois des quatre autres c'est 32.
#            profil.sh refait ces mesures sur votre machine et dit le plus rapide colonne par colonne.
#   TB       threads quand le modèle calcule plusieurs tokens ensemble (lecture d'un prompt, vérification
#            des tokens du drafter), option -tb du serveur ; T par défaut. À laisser égal à T avec un
#            drafter : mesuré à 32/64, un pas dure 94 ms au lieu de 83, le temps de réveiller les threads.
#   CTX      contexte, 131072 par défaut. Les conversations gardées dans CACHE_DIR ne tiennent pas à cette
#            taille : après un changement de CTX, le serveur reprend celles qui tiennent dans le nouveau
#            contexte et laisse les autres dans le dossier, pour un serveur au contexte plus grand.
#            Elles tiennent en revanche à UBATCH : écrites avec une autre taille de lot, elles restent
#            dans le dossier sans être reprises. Le serveur dit à son démarrage combien il en laisse.
#   UBATCH   tokens du prompt lus ensemble (option -ub du serveur), 2048 par défaut. Avec --swa-compress, les
#            19 dernières couches de DeepSeek-V4.1 ne sont calculées que sur les 256 derniers tokens de chaque
#            lot : plus le lot est grand, moins de tokens du prompt y passent. Mesuré sur 2 x 16 cœurs avec un
#            prompt de 15761 tokens : 245 tokens/s par lots de 512, 329 par lots de 2048. La vitesse du texte
#            produit ne change pas. UBATCH=512 revient au réglage du serveur.
#   WEBUI    page web du serveur : llamacpp (celle de llama.cpp, par défaut), auto (celle d'ik_llama.cpp)
#            ou none (aucune)
#   PARALLEL_TOOLS  1 par défaut : le modèle peut appeler plusieurs outils dans une même réponse, ce que
#            DeepSeek-V4.1-Flash-1214 fait pour économiser des allers-retours. Sans cela le serveur n'en laissait
#            passer qu'un, sauf pour un client qui demandait parallel_tool_calls. 0 : un appel par réponse.
#   LATE_TOOLS  0 par défaut. LATE_TOOLS=1 : quand un client ajoute un outil au milieu d'une conversation, le
#            serveur le déclare à cet endroit et laisse la liste du début comme elle était. Sans cela la liste
#            change au début du prompt et toute la conversation est relue : des minutes pour quelques centaines
#            de milliers de tokens. Le modèle voit alors un autre prompt, celui du chargement différé des outils
#            de DeepSeek ; ce que cela change à ses réponses n'est pas mesuré. Un outil retiré ou modifié fait
#            toujours relire. Avec CACHE_DIR, le serveur s'en souvient après un redémarrage.
#   CACHE_DIR  dossier où le serveur garde les conversations qu'il met de côté (son cache de prompts, limité
#            à 100000 Mio). Vide par défaut : elles restent dans la mémoire du serveur et se perdent quand
#            il s'arrête. Avec CACHE_DIR=/mnt/dscache/cache elles vont dans des fichiers sur un RAM disk,
#            /mnt/dscache, que ce script monte pour votre compte seul : le serveur les retrouve à son
#            redémarrage. À son arrêt (un seul Ctrl+C : il finit d'abord la réponse en cours, un deuxième
#            l'arrête sans rien écrire) il y ajoute la conversation en cours. S'il est tué ou plante, une
#            conversation revient dans l'état où elle a été écrite la dernière fois, et la suite se relit.
#            Rien ne survit à un redémarrage de la machine.
#   CACHE_DISK taille du RAM disk /mnt/dscache, 120G par défaut (il n'occupe que ce qu'on y écrit). Quand
#            il est plein, le serveur retire les conversations les plus anciennes.
#            CACHE_DIR peut aussi être un dossier sur un disque local (SSD), pas sur le NFS : les
#            conversations n'y prennent alors pas de mémoire. Pas encore essayé.
#   CACHE_RAM  taille du cache de prompts en Mio (option -cram du serveur) : au-delà, le serveur retire les
#            conversations les plus anciennes. 100000 par défaut. Quand ce cache est en mémoire (sans
#            CACHE_DIR, ou avec CACHE_DIR sur le RAM disk) et que CACHE_RAM n'est pas réglé, le script le
#            limite à la moitié de ce qui reste disponible après le chargement, moins RESERVE, et le dit :
#            sur une machine où le modèle prend presque toute la mémoire, 100000 Mio de conversations
#            mises de côté feraient arrêter le serveur par Linux. La moitié est un choix, pas une mesure :
#            le reste va au serveur, dont la mémoire n'est pas mesurée sur une telle machine.
#   CKPT_EVICTION  quels points de reprise d'une conversation le serveur garde quand il en a 32 (option
#            -ctx-ckpt-e) : vide = celui du serveur, lcp depuis rhel8-b5450 (ceux de la fin des prompts, de
#            l'endroit où un nouveau prompt quitte le précédent, et d'avant le dernier message ; puis ceux qui
#            laissent le plus petit trou, compté davantage près de la fin) ; variance = comme avant (des
#            points espacés régulièrement). Pas encore mesuré.
#   LLAMA_CKPT_FULL  1 = des points de reprise entiers, comme avant rhel8-b5412. Par défaut un point de reprise
#            d'une conversation ne recopie plus les lignes compressées de tout ce qui le précède : 30 à
#            90 Mio au lieu de 1543 à 424 147 tokens (mesuré avec rhel8-b5408), où les 32 points de reprise
#            faisaient un fichier de 25 Go. reprises.sh compare les deux sur votre machine. Comme
#            GGML_AMX_ATTN, c'est une variable du serveur, passée telle quelle depuis ~/.deepseek.conf.
#   LLAMA_SSE_KEEPALIVE  secondes sans résultat après lesquelles une requête en flux ("stream": true) reçoit
#            une ligne que les clients ignorent, puis une à chaque fois, jusqu'au premier token (10 par défaut,
#            0 = rien, comme avant rhel8-b5421). Une variable du serveur, passée telle quelle elle aussi.
#   GGML_AMX_ATTN  1 = l'attention d'un prompt passe elle aussi par les tuiles AMX du processeur. Mesuré avec
#            rhel8-b5390 : un prompt de 12 616 tokens lu à 452 tokens/s au lieu de 359, la production de
#            texte inchangée. Ce n'est pas le réglage par défaut : le calcul y est arrondi à 8 bits
#            significatifs, le texte produit après un même prompt n'est plus le même, et la qualité des
#            réponses n'a pas été comparée. Ce n'est pas un réglage de ce script mais une variable du
#            serveur : comme toute ligne NOM=valeur de ~/.deepseek.conf, elle lui est passée telle quelle.
#
# Le serveur lancé est celui de la version dans laquelle se trouve ce script ; un dossier ik_llama en
# premier argument en choisit une autre.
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
# les cœurs physiques (la moitié des processeurs logiques avec l'hyperthreading)
COEURS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
[ "$COEURS" -gt 0 ] 2>/dev/null || COEURS=$(nproc)
NFS=${NFS:?"Indiquez le dossier des fichiers convertis : NFS=... dans ~/.deepseek.conf ou devant la commande"}
P=${P:-DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8}
M=${M:-$P}
# les nœuds de mémoire de la machine : une copie des poids par socket s'il y en a deux, sinon une seule
NOEUDS=$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l || true)
[ "$NOEUDS" -gt 0 ] 2>/dev/null || NOEUDS=1
if [ -z "${COPIES:-}" ]; then
    if [ "$NOEUDS" -ge 2 ]; then COPIES=2; else COPIES=1; fi
fi
RESERVE=${RESERVE:-16}
FORCER=${FORCER:-0}
# le drafter : sa conversion (llama-quantize --repack ... Q8_0_R8) si elle est dans NFS, sinon l'original
if [ -z "${DRAFT+x}" ]; then
    DRAFT=dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
    [ ! -f "$NFS/${DRAFT%.gguf}-R8.gguf" ] || DRAFT=${DRAFT%.gguf}-R8.gguf
fi
SPEC=${SPEC:-dspark:n_max=4}
PASSAGES=${PASSAGES:-0}
PASSAGES_MIN=${PASSAGES_MIN:-12}
MMPROJ=${MMPROJ:-}
API_KEY=${API_KEY:-}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
# Les threads, d'après les mesures de rhel8-b5379 (cinq sujets par passe) : un par cœur physique, avec ou sans
# drafter. Un par processeur logique donne 21.5 tokens/s au lieu de 22.9 sans drafter et 28.3 au lieu de
# 29.6 avec ; TB différent de T perd 11 ms à chaque pas du drafter.
T=${T:-$COEURS}
TB=${TB:-}
CTX=${CTX:-131072}
UBATCH=${UBATCH:-2048}
WEBUI=${WEBUI:-llamacpp}
PARALLEL_TOOLS=${PARALLEL_TOOLS:-1}
LATE_TOOLS=${LATE_TOOLS:-0}
CACHE_DIR=${CACHE_DIR:-}
CACHE_RAM_REGLE=${CACHE_RAM:-}
CACHE_RAM=${CACHE_RAM:-100000}
CACHE_DISK=${CACHE_DISK:-120G}

# --- vérifications ---------------------------------------------------------
[ "$(id -u)" -ne 0 ] || { echo "Lancez ce script avec votre compte habituel, pas en root."; exit 1; }
[ -x "$IK_DIR/llama-server" ] || { echo "llama-server introuvable dans $IK_DIR"; exit 1; }
case $COPIES in
    1) ;;
    2|shard) [ "$NOEUDS" -ge 2 ] || { echo "COPIES=$COPIES demande deux nœuds de mémoire, cette machine en a $NOEUDS."; exit 1; } ;;
    *) echo "COPIES vaut 1, 2 ou shard."; exit 1 ;;
esac
if [ "$COPIES" = shard ]; then
    [ "$M" = "$P" ] || { echo "COPIES=shard découpe le modèle P ($P) : M doit être le même (M=$M)."; exit 1; }
    [ -x "$IK_DIR/llama-numa-split" ] || { echo "llama-numa-split introuvable dans $IK_DIR : COPIES=shard demande rhel8-b5441 ou plus récent."; exit 1; }
fi
[[ $RESERVE =~ ^[0-9]+$ ]] || { echo "RESERVE est un nombre de Gio."; exit 1; }
[[ $CACHE_RAM =~ ^[0-9]+$ ]] || { echo "CACHE_RAM est un nombre de Mio."; exit 1; }
[[ $PASSAGES =~ ^[0-9]+$ ]] || { echo "PASSAGES est un nombre de tokens, 15 au plus, ou 0."; exit 1; }
[[ $PASSAGES_MIN =~ ^[0-9]+$ ]] && [ "$PASSAGES_MIN" -ge 2 ] && [ "$PASSAGES_MIN" -le 64 ] || { echo "PASSAGES_MIN est un nombre de tokens, de 2 à 64."; exit 1; }
case $PARALLEL_TOOLS in 0|1) ;; *) echo "PARALLEL_TOOLS vaut 0 ou 1."; exit 1 ;; esac
case $LATE_TOOLS in 0|1) ;; *) echo "LATE_TOOLS vaut 0 ou 1."; exit 1 ;; esac
case $HOST in
    127.0.0.1|localhost|::1) ;;
    *) [ -n "$API_KEY" ] || { echo "HOST=$HOST ouvre le serveur au réseau : indiquez API_KEY (dans ~/.deepseek.conf ou devant la commande)."; exit 1; } ;;
esac
case $MMPROJ in
    */*) echo "MMPROJ est le nom d'un fichier du dossier NFS, sans chemin : $MMPROJ"; exit 1 ;;
esac
for f in "$NFS/$P-00001-of-00009.gguf" "$NFS/$P-00008-of-00009.gguf" ${DRAFT:+"$NFS/$DRAFT"} ${MMPROJ:+"$NFS/$MMPROJ"}; do
    [ -f "$f" ] || { echo "Fichier introuvable : $f (le NFS est-il monté ?)"; exit 1; }
done
sudo -v   # demande le mot de passe sudo une fois, dès le début

# --- RAM disks -------------------------------------------------------------
# monter <dossier> <options> : ne monte que si rien n'est déjà monté à cet endroit
monter() {
    sudo mkdir -p "$1"
    if mountpoint -q "$1"; then
        echo "$1 est déjà monté, je le garde tel quel."
    else
        sudo mount -t tmpfs -o "$2" tmpfs "$1"
    fi
}
monter /mnt/ramdisk size=200G,huge=always,mpol=interleave
if [ "$COPIES" != 1 ]; then
    monter /mnt/ds0 size=300G,huge=always,mpol=bind:0
    monter /mnt/ds1 size=300G,huge=always,mpol=bind:1
else
    # une seule copie : sur tous les nœuds de la machine, s'il y en a plusieurs
    monter /mnt/ds0 size=300G,huge=always,mpol=interleave
fi
mkdir -p /mnt/ramdisk/model
# le cache de prompts du serveur, s'il est demandé sur son RAM disk (le serveur crée le dossier lui-même)
case $CACHE_DIR in
    /mnt/dscache|/mnt/dscache/*)
        # huge=within_size : de grandes pages pour les conversations, qui s'écrivent et se relisent alors plus vite, et
        # pas pour les petits fichiers, qui prendraient 2 Mio chacun
        monter /mnt/dscache "size=$CACHE_DISK,huge=within_size,mpol=interleave,mode=0700,uid=$(id -u),gid=$(id -g)"
        # monté par une version d'avant : l'option s'ajoute sans rien démonter, pour les fichiers écrits ensuite
        if ! grep -q '^[^ ]* /mnt/dscache tmpfs [^ ]*huge=' /proc/mounts; then
            if sudo mount -o remount,huge=within_size /mnt/dscache; then
                echo "/mnt/dscache : de grandes pages pour les conversations écrites à partir de maintenant"
            else
                echo "/mnt/dscache reste sans grandes pages : les conversations s'y écrivent moins vite."
            fi
        fi
        ;;
esac

# Les fichiers découpés pour COPIES=shard n'ont pas les experts : ils ne servent qu'à --numa-shard, et rsync les
# croirait complets (même taille). Sans COPIES=shard, ils sont effacés pour que les fichiers entiers reviennent.
if [ "$COPIES" != shard ]; then
    for f in "$NFS"/$P-0000[1-79]-of-00009.gguf; do
        n=$(basename "$f")
        if [ -e "/mnt/ds0/$n.ikshard" ] || [ -e "/mnt/ds1/$n.ikshard" ]; then
            echo "== $n a été découpé pour COPIES=shard : je l'efface de /mnt/ds0 et /mnt/ds1 pour le recopier entier"
            rm -f -- "/mnt/ds0/$n" "/mnt/ds0/$n.ikshard" "/mnt/ds1/$n" "/mnt/ds1/$n.ikshard"
        fi
    done
fi

# --- la place en mémoire ---------------------------------------------------
# manque <fichier> <dossier> : les octets à écrire pour que ce fichier soit dans ce dossier (0 s'il y est déjà)
manque() {
    local source cible
    source=$(stat -Lc %s "$1" 2>/dev/null || echo 0)
    cible=$(stat -Lc %s "$2/$(basename "$1")" 2>/dev/null || echo -1)
    if [ "$source" = "$cible" ]; then echo 0; else echo "$source"; fi
}
A_CHARGER=0
if [ "$COPIES" = shard ]; then
    # ce que llama-numa-split écrirait, moins la place des fichiers qu'il remplace (il les efface d'abord)
    DECOUPE=$("$IK_DIR/llama-numa-split" --check /mnt/ds0 /mnt/ds1 "$NFS"/$P-0000[1-79]-of-00009.gguf 2>/dev/null | awk '/^bytes to write:/ { print $4 }' || true)
    [[ $DECOUPE =~ ^[0-9]+$ ]] || { echo "llama-numa-split --check a échoué :"; "$IK_DIR/llama-numa-split" --check /mnt/ds0 /mnt/ds1 "$NFS"/$P-0000[1-79]-of-00009.gguf; exit 1; }
    if [ "$DECOUPE" -gt 0 ]; then
        for f in "$NFS"/$P-0000[1-79]-of-00009.gguf; do
            for d in /mnt/ds0 /mnt/ds1; do
                for g in "$d/$(basename "$f")" "$d/$(basename "$f").ikshard"; do
                    [ ! -f "$g" ] || DECOUPE=$((DECOUPE - $(du -B1 "$g" | cut -f1)))
                done
            done
        done
        [ "$DECOUPE" -gt 0 ] || DECOUPE=0
    fi
    A_CHARGER=$DECOUPE
    for f in ${DRAFT:+"$NFS/$DRAFT"}; do
        A_CHARGER=$((A_CHARGER + $(manque "$f" /mnt/ds0) + $(manque "$f" /mnt/ds1)))
    done
else
    for f in "$NFS"/$P-0000[1-79]-of-00009.gguf ${DRAFT:+"$NFS/$DRAFT"}; do
        A_CHARGER=$((A_CHARGER + $(manque "$f" /mnt/ds0)))
        [ "$COPIES" = 1 ] || A_CHARGER=$((A_CHARGER + $(manque "$f" /mnt/ds1)))
    done
fi
[ -z "$MMPROJ" ] || A_CHARGER=$((A_CHARGER + $(manque "$NFS/$MMPROJ" /mnt/ds0)))
A_CHARGER=$((A_CHARGER + $(manque "$NFS/$P-00008-of-00009.gguf" /mnt/ramdisk/model)))
DISPONIBLE=$(awk '/^MemAvailable:/ { printf "%d", $2*1024 }' /proc/meminfo)
if [ "$A_CHARGER" -gt 0 ]; then
    echo "== À charger en RAM : $((A_CHARGER >> 30)) Gio ; mémoire disponible : $((DISPONIBLE >> 30)) Gio ; réserve demandée : $RESERVE Gio"
    if [ $((A_CHARGER + (RESERVE << 30))) -gt "$DISPONIBLE" ]; then
        if [ "$A_CHARGER" -gt "$DISPONIBLE" ]; then
            echo "Cela ne tient pas : il manque $(( (A_CHARGER - DISPONIBLE) >> 30 )) Gio, sans compter le serveur et le système."
        else
            echo "Cela ne tient pas : il resterait $(( (DISPONIBLE - A_CHARGER) >> 30 )) Gio pour le serveur et le système."
        fi
        echo "Le serveur occupe plusieurs dizaines de Gio quand CTX est grand, et Linux l'arrête quand la mémoire manque."
        if [ "$COPIES" = 2 ]; then
            echo "COPIES=shard ne garde les experts qu'une fois, partagés entre les sockets ; COPIES=1 charge tous les poids une fois (277 Gio de moins avec ce modèle)."
        fi
        if [ "$FORCER" != 1 ]; then
            echo "Rien n'a été chargé. RESERVE=<Gio> change la réserve, FORCER=1 charge quand même."
            exit 1
        fi
        echo "FORCER=1 : le chargement se fait quand même."
    fi
fi

# --- chargement (ne recopie que ce qui manque) -----------------------------
if [ "$COPIES" = shard ]; then
    echo "== Poids découpés entre les deux sockets (llama-numa-split ; rien à faire s'ils le sont déjà)"
    "$IK_DIR/llama-numa-split" /mnt/ds0 /mnt/ds1 "$NFS"/$P-0000[1-79]-of-00009.gguf || { echo "Le découpage a échoué."; exit 1; }
    if [ -n "$DRAFT$MMPROJ" ]; then
        echo "== Drafter et encodeur d'images, s'ils sont demandés, vers le socket 0"
        rsync -a --size-only --inplace --info=progress2 ${DRAFT:+"$NFS/$DRAFT"} ${MMPROJ:+"$NFS/$MMPROJ"} /mnt/ds0/
    fi
    if [ -n "$DRAFT" ]; then
        echo "== Drafter vers le socket 1"
        rsync -a --size-only --inplace --info=progress2 "/mnt/ds0/$DRAFT" /mnt/ds1/
    fi
else
    if [ "$COPIES" = 2 ]; then
        echo "== Poids et drafter vers le socket 0"
    else
        echo "== Poids et drafter en RAM, une seule copie"
    fi
    rsync -a --size-only --inplace --info=progress2 "$NFS"/$P-0000[1-79]-of-00009.gguf ${DRAFT:+"$NFS/$DRAFT"} ${MMPROJ:+"$NFS/$MMPROJ"} /mnt/ds0/
    if [ "$COPIES" = 2 ]; then
        echo "== Copie vers le socket 1"
        rsync -a --size-only --inplace --info=progress2 /mnt/ds0/$P-0000[1-79]-of-00009.gguf ${DRAFT:+"/mnt/ds0/$DRAFT"} /mnt/ds1/
    fi
fi
echo "== Table engram"
rsync -a --size-only --inplace --info=progress2 "$NFS/$P-00008-of-00009.gguf" /mnt/ramdisk/model/
ln -sfn "/mnt/ramdisk/model/$P-00008-of-00009.gguf" "/mnt/ds0/$P-00008-of-00009.gguf"

sync
echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
echo "== Modèle en RAM. Mémoire partagée par socket :"
grep -H "Shmem:" /sys/devices/system/node/node*/meminfo
free -g

if [ ! -e "/mnt/ds0/$M-00001-of-00009.gguf" ]; then
    echo "Le modèle $M n'est pas en RAM. S'il vient de recompresser.sh, relancez recompresser.sh : il le réinstalle sans le recalculer."
    exit 1
fi

# Le cache de prompts : en mémoire sans CACHE_DIR ou avec CACHE_DIR sur le RAM disk. Dans ce cas, et si
# CACHE_RAM n'est pas réglé, il ne peut pas dépasser la moitié de ce qui reste disponible moins RESERVE.
CACHE_EN_RAM=1
case $CACHE_DIR in
    "") ;;
    /mnt/dscache|/mnt/dscache/*) ;;
    *) CACHE_EN_RAM=0 ;;
esac
if [ "$CACHE_EN_RAM" = 1 ] && [ -z "$CACHE_RAM_REGLE" ]; then
    RESTE=$(awk '/^MemAvailable:/ { printf "%d", $2/1024 }' /proc/meminfo)
    # les conversations déjà sur le RAM disk font partie du cache : elles ne lui retirent pas de place
    if [ -n "$CACHE_DIR" ] && [ -d "$CACHE_DIR" ]; then
        RESTE=$(( RESTE + $(du -sk "$CACHE_DIR" 2>/dev/null | cut -f1 || echo 0) / 1024 ))
    fi
    PLAFOND=$(( (RESTE - RESERVE*1024) / 2 ))
    [ "$PLAFOND" -gt 0 ] || PLAFOND=0
    if [ "$PLAFOND" -lt "$CACHE_RAM" ]; then
        CACHE_RAM=$PLAFOND
        echo "== Cache de prompts limité à $CACHE_RAM Mio : il est en mémoire et il reste $RESTE Mio disponibles (CACHE_RAM=<Mio> le règle, CACHE_DIR sur un disque local le sort de la mémoire)"
        [ "$CACHE_RAM" -gt 0 ] || echo "   Sans cache : une conversation quittée se relit depuis le début quand on y revient."
    fi
fi

# --- serveur ---------------------------------------------------------------
ARGS=(-m "/mnt/ds0/$M-00001-of-00009.gguf"
      -t "$T" -c "$CTX" -cram "$CACHE_RAM" --jinja --swa-compress --host "$HOST" --port "$PORT" --webui "$WEBUI")
[ "$COPIES" = 1 ] || ARGS+=(--numa-mirror /mnt/ds1)
[ "$COPIES" != shard ] || ARGS+=(--numa-shard)
[ -z "$TB" ]      || ARGS+=(-tb "$TB")
[ -z "$API_KEY" ] || ARGS+=(--api-key "$API_KEY")
# les passages déjà écrits d'abord, puis le drafter : le serveur les essaie dans cet ordre
[ "$PASSAGES" = 0 ] || ARGS+=(--spec-type "copy:n_max=$PASSAGES,ngram_size_n=$PASSAGES_MIN")
[ -z "$DRAFT" ]   || ARGS+=(-md "/mnt/ds0/$DRAFT" --spec-type "$SPEC")
[ -z "$MMPROJ" ]  || ARGS+=(--mmproj "/mnt/ds0/$MMPROJ")
[ -z "$CACHE_DIR" ] || ARGS+=(-cram-dir "$CACHE_DIR")
[ -z "${CKPT_EVICTION:-}" ] || ARGS+=(-ctx-ckpt-e "$CKPT_EVICTION")
[ "$PARALLEL_TOOLS" = 0 ] || ARGS+=(--parallel-tool-calls)
[ "$LATE_TOOLS" = 0 ] || ARGS+=(--late-tools)
ARGS+=(-b "$((UBATCH > 2048 ? UBATCH : 2048))" -ub "$UBATCH")
echo "== Démarrage du serveur sur $HOST:$PORT, $T threads${TB:+ ($TB pour les lots de tokens)}, modèle $M${MMPROJ:+, images avec $MMPROJ} (Ctrl+C pour l'arrêter)"
cd "$IK_DIR"
exec numactl --interleave=all ./llama-server "${ARGS[@]}"
