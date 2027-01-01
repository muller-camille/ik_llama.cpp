#!/bin/bash
# Mesure sur cette machine ce que le serveur donne selon la façon de le lancer, et chronomètre les
# opérations du modèle. Les réglages par défaut de deepseek.sh viennent de son résultat, et c'est lui qu'il
# faut relancer pour savoir si un autre réglage ferait mieux : rien ne se mesure ailleurs que sur le serveur.
#
#   ./profil.sh                      toutes les passes, avec le drafter rangé à côté du modèle
#   ./profil.sh <fichier drafter>    les mêmes, avec ce drafter
#   DRAFT= ./profil.sh               sans drafter (en csh : env DRAFT= ./profil.sh)
#
# Le script mesure la version dans laquelle il se trouve. Un dossier ik_llama en premier argument en
# choisit une autre : ./profil.sh <dossier ik_llama> [fichier drafter]
# Le modèle est celui que deepseek.sh charge (M, sinon P, de ~/.deepseek.conf), sur /mnt/ds0.
# Autre modèle : MODEL=/mnt/ds0/...-R8Q6-00001-of-00009.gguf ./profil.sh ...
#
# Ce qui est mesuré, sans puis avec le drafter :
#   1. les nombres de threads (THREADS), après une question courte puis après un texte long (au-delà de 256
#      tokens de contexte l'attention ne suit plus le même chemin dans le code, et le texte long donne la
#      vitesse de lecture d'un prompt). Sur une machine à hyperthreading : un thread par cœur physique, puis
#      un par processeur logique. Dans chaque cas la première passe est celle de deepseek.sh sans réglage,
#      la passe de référence : un thread par cœur physique, ou T (et TB) s'ils sont réglés ;
#   2. un réglage changé à la fois (VARS), après le texte long, avec les threads de la passe de référence.
# Chaque passe fait plusieurs essais : ESSAIS requêtes de N_PREDICT tokens, chacune sur un autre sujet (le
# premier est celui de toutes les mesures précédentes, l'histoire de Paris), et après le texte long les
# LECTURES premières lisent chacune un texte neuf, que le serveur ne peut pas reprendre de son cache. Le
# résultat donne chaque essai, la moyenne et les extrêmes. Plusieurs sujets, parce qu'avec le drafter la
# vitesse tient au texte : sur un seul, deux passes qui n'écrivent pas le même ne se comparent pas.
#
# MESSAGES="30 200 1000" ./profil.sh mesure autre chose : ce qu'on attend après un message court dans une
# conversation longue. Une seule passe (et une par réglage de VARS) : le serveur lit le texte long, puis reçoit
# N_MESSAGES messages de chacune de ces longueurs, chacun à la suite de tout ce qui précède, réponses comprises.
# Le résultat donne pour chacun les tokens lus, le temps de lecture, le temps avant le premier token de la
# réponse et ce que le serveur fait en dehors de la lecture (retrouver la conversation, points de reprise).
#
# Avec un drafter, le résultat donne aussi pour chaque passe les pas du drafter (une proposition et sa
# vérification par le modèle) : leur durée (ms/pas) et les tokens produits par pas (tok/pas).
#
# Sur une machine à 2 x 16 cœurs et hyperthreading, avec un drafter : 32 passes, environ 2 heures, pendant
# lesquelles le serveur habituel doit rester arrêté. RAPIDE=1 en fait 14 en 25 minutes. Ctrl+C arrête le
# script et écrit le résumé des passes déjà faites.
#
#   RAPIDE     1 = la version courte : 2 essais par passe, une seule lecture du texte long, et les trois
#              réglages GGML_AMX=0, GGML_AMX_ATTN=1 et UBATCH=512
#   THREADS    les nombres de threads à mesurer. Par défaut les cœurs physiques puis les processeurs
#              logiques (32 et 64 sur 2 x 16 cœurs à hyperthreading). a/b = a threads pour un token seul et
#              b pour les lots de tokens (options -t et -tb du serveur) : mesuré avec rhel8-b5379, 32/64
#              perd 11 ms par pas du drafter, le temps de réveiller les threads à chaque changement
#   T, TB      les threads de deepseek.sh s'ils sont réglés (~/.deepseek.conf) : ceux de la passe de référence
#   VARS       les réglages à essayer tour à tour. Par défaut tous ceux qui se comparent :
#              - UBATCH=512 et UBATCH=4096 lisent le prompt par lots de 512 ou de 4096 tokens au lieu de 2048 :
#                ce n'est pas une variable du serveur mais son option -ub, la ligne « texte lu » dit ce que
#                cela change ;
#              - GGML_AMX=0 lit le prompt sans les tuiles AMX du processeur (Sapphire Rapids et suivants) :
#                les produits des matrices Q8_0_R8 par un lot de tokens reprennent les noyaux AVX-512 ;
#              - GGML_AMX_ATTN=1 fait passer aussi l'attention d'un lot de tokens par les tuiles AMX : c'est
#                le seul réglage de la liste qui ajoute quelque chose au lieu de le couper. Il n'est pas
#                celui de deepseek.sh : cette passe dit ce qu'il donne (ligne « texte lu », et
#                FLASH_ATTN_EXT dans le chronométrage ; 452 tokens/s lus au lieu de 359 avec rhel8-b5390
#                sur 2 x 16 cœurs). Les requêtes, les lignes du cache et les poids de l'attention y sont
#                arrondis à 8 bits significatifs (bf16), et le texte produit n'est plus le même ;
#              - GGML_INDEXER_512=0 reprend l'ancien indexeur à la place de celui en AVX-512 ;
#              - GGML_FA_ROW_GROUPS=-1 tire au sort la grille de threads de l'attention à chaque nœud, et le
#                chronométrage dit ce que chacune a coûté (les tokens/s de ces passes ne se comparent donc
#                pas aux autres) ;
#              - GGML_LAZY_CONCAT=0 recopie le cache en un bloc avant l'attention ; GGML_FA_SKIP_MASKED=0
#                calcule l'attention sur tout le cache ; GGML_SHARE_ROWS=0, GGML_HC_PROJ=0,
#                GGML_SERIAL_NODES=0 et IQK_PREFETCH=0 coupent chacun une optimisation de la lecture des poids ;
#              - GGML_NUMA_BARRIER=0 reprend l'attente des threads en un seul niveau : sans lui, les threads
#                d'un socket s'attendent entre eux, puis un seul par socket attend l'autre (rhel8-b5447)
#              - GGML_INDEXER_PAR=0 laisse un seul thread choisir les lignes de l'indexeur pour un token qui
#                s'écrit (ou les quelques tokens d'un brouillon), comme avant rhel8-b5459 ; avec un contexte long
#                (CONTEXTE=100000) seulement, où il y a assez de lignes pour que tous les threads s'y mettent
#              - GGML_INDEXER_AMX=0 fait calculer les scores de l'indexeur en AVX-512, comme jusqu'à rhel8-b5472, au
#                lieu des tuiles AMX : les mêmes lignes, donc le même texte ; l'écart grandit avec le contexte
#                (CONTEXTE=100000)
#              - GGML_INDEXER_ROUGH=0 fait calculer les trois produits AMX de l'indexeur pour toutes les lignes, comme jusqu'à
#                rhel8-b5489, au lieu d'un seul d'abord et du reste pour les lignes qu'il laisse indécises : les mêmes
#                lignes, donc le même texte ; l'écart se voit avec un contexte long (INDEXER_TOPK)
#              - GGML_AMX_EXPERTS=0 fait calculer les experts d'un lot en AVX-512, comme jusqu'à rhel8-b5475, au lieu des
#                tuiles AMX : les mêmes résultats au bit près, donc le même texte ; l'écart se voit à la lecture
#                (MOE_FUSED_UP_GATE et MUL_MAT_ID), avec n'importe quelle longueur de texte. Un nombre à la place de
#                0 : à partir de combien de tokens par expert les tuiles servent (16 sans rien dire)
#              - hors de la liste : GGML_AMX_EXPERTS_BF16=1 calcule les experts d'un lot en bf16, plus près du résultat exact et
#                sans doute plus vite ; le texte n'est plus le même, l'empreinte non plus. À comparer avec
#                VARS=GGML_AMX_EXPERTS_BF16=1 (MOE_FUSED_UP_GATE et MUL_MAT_ID, à la lecture)
#              - hors de la liste : GGML_AMX_EXPERTS_PASSES=0, avec GGML_AMX_EXPERTS_BF16=1, prend toutes les colonnes d'un expert
#                à la fois, comme jusqu'à rhel8-b5508, au lieu de plusieurs passes ; même texte (les deux mêmes opérations)
#              - hors de la liste : GGML_AMX_SHARED_BF16=1 fait de même pour l'expert partagé d'un lot (FUSED_UP_GATE, à la
#                lecture) ; encore un autre texte, et une autre empreinte
#              - GGML_INDEXER_TOGETHER=0 : dans l'indexeur d'un lot, les lignes de clés sont celles des tuiles AMX, comme
#                jusqu'à rhel8-b5503, au lieu des têtes (INDEXER_TOPK, à la lecture) ; même texte
#              - LLAMA_CKPT_PLAN=0 : pendant la lecture, un point de reprise après chaque lot, comme jusqu'à rhel8-b5503, au lieu
#                de ceux qui restent à la fin (ligne « checkpoint of the conversation after a batch ») ; même texte
#              - GGML_EXPERT_PIECES=32 coupe les lignes de chaque expert d'un lot en 32 morceaux, un par thread comme
#                jusqu'à rhel8-b5485, au lieu de morceaux plus grands ; GGML_AMX_MUL=0 partage les autres produits d'un
#                lot par lignes seulement, comme jusqu'à rhel8-b5485, au lieu de lignes et de tokens (1 : sans les blocs
#                de colonnes) ; GGML_AMX_SHARED_EXPERT=0 laisse les matrices up et gate de l'expert partagé à
#                l'AVX-512. Mêmes résultats au bit près ; l'écart se voit à la lecture, opération par opération
#              - GGML_HC_BATCH=0 calcule les hyper-connexions d'un lot en trois opérations, comme jusqu'à rhel8-b5477, au
#                lieu d'une seule où chaque thread a ses propres tokens : mêmes résultats au bit près ; se voit à la
#                lecture (HC_PROJ, ou RMS_NORM et MUL_MAT hc_*_fn). Un nombre plus grand que 1 : combien de tokens à la fois
#              - GGML_HC_JOIN=0 écrit les flux des hyper-connexions de tout un lot avant de les relire, comme jusqu'à
#                rhel8-b5491, au lieu de faire les deux ensemble, 32 tokens à la fois : mêmes résultats au bit près ; se
#                voit à la lecture (HC_POST et HC_PROJ, ou HC_POST + HC_PROJ)
#              - hors de la liste : GGML_AMX_TILES_AHEAD=2 fait demander d'avance leurs données aux noyaux AMX d'un lot ; la
#                distance à essayer est la plus rapide de llama-amx-bench ; même texte
#              - GGML_AMX_LARGE_PAGES=0 : ce que les threads gardent sous la main pour AMX dans des pages de 4 ko au lieu de
#                2 Mo, comme jusqu'à rhel8-b5495 ; même texte
#              - GGML_FA_SKIP_MASKED=128 : les couches 0 et 1 d'un lot laissent de côté les lignes que personne ne voit par
#                blocs de 128, comme jusqu'à rhel8-b5496, au lieu de 32 (FLASH_ATTN_EXT, à la lecture) ; même texte
#              - hors de la liste : GGML_AMX_WINDOW=1, avec GGML_AMX_ATTN=1, fait passer ces deux couches par AMX ; le texte
#                n'est plus le même, l'empreinte non plus
#              - GGML_AMX_STREAM=0 : les plus gros résultats d'un lot passent tous par les caches, comme jusqu'à rhel8-b5504
#                sans ce réglage, au lieu d'écrire ceux des experts et de attn_q_b directement en mémoire ; 2 : tous
#                directement en mémoire, comme GGML_AMX_STREAM=1 jusqu'à rhel8-b5504 (MOE_FUSED_UP_GATE, MUL_MAT_ID,
#                attn_q_b, FLASH_ATTN_EXT et attn_output_a, à la lecture) ; même texte
#              - GGML_DRAFT_JOIN=0 : les threads se rejoignent après chaque petite étape d'un brouillon, comme jusqu'à
#                rhel8-b5501, au lieu d'en faire quatre au passage (à la génération : MUL_MULTI_ADD, ADD, HC_POST + HC_PROJ,
#                FUSED_RMS_NORM attn_norm et ffn_norm, ROPE_BACK, CONT attn_wo_a) ; même texte
#              - GGML_AMX_MUL_SHARE=0 : dans un lot, chaque thread calcule sa part d'une matrice et rien de plus, comme jusqu'à
#                rhel8-b5501, au lieu de prendre des tokens aux autres quand il a fini (attn_q_b et ffn_down_shexp ; après
#                rhel8-b5504 aussi FLASH_ATTN_EXT, attn_output_a, attn_output_b et FUSED_UP_GATE, à la lecture) ; même texte
#              - GGML_AMX_LOTS_AHEAD=0 : dans un lot, les matrices et les experts ne demandent pas d'avance les 32 tokens suivants
#                pendant qu'ils calculent avec les précédents, comme jusqu'à rhel8-b5510 ; même texte
#              - GGML_ENGRAM_JOIN=0 : à la lecture, la mémoire des n-grammes s'ajoute aux flux en une dizaine d'opérations, comme
#                jusqu'à rhel8-b5510, au lieu d'une seule (ENGRAM_ADD engram_out) ; même texte
#              - GGML_INDEXER_KEYS_AHEAD=0 : pour un brouillon, l'indexeur ne demande pas d'avance les clés suivantes, et
#                GGML_INDEXER_GUESS=0 : il cherche les meilleures lignes en partant de rien, au lieu de partir de l'endroit où il
#                a fini au pas précédent ; comme jusqu'à rhel8-b5511 ; même texte (INDEXER_TOPK, contexte long)
#              - GGML_EXPERTS_JOIN=0 : pour un brouillon, l'expert partagé est calculé avant les autres, comme jusqu'à
#                rhel8-b5511, au lieu de l'être en même temps ; même texte (FUSED_UP_GATE + MOE_FUSED_UP_GATE, MUL_MAT + MUL_MAT_ID)
#              - GGML_MOE_CHOICE=0 : les experts sont choisis en six étapes, comme jusqu'à rhel8-b5496 (lignes UNARY
#                ffn_moe_probs, ARGSORT et SUM_ROWS, à la génération) ; même texte
#              - GGML_RESULTS_BF16=0, avec GGML_AMX_ATTN=1 : les résultats de l'attention d'un lot écrits en 32 bits, comme
#                jusqu'à rhel8-b5495 (FLASH_ATTN_EXT, attn_output_a, CONT et attn_output_b, à la lecture) ; même texte
#              - LLAMA_LOGITS_IN_PLACE=0 et LLAMA_DRAFT_ROWS=0 : le travail d'un seul thread entre les graphes d'un pas du
#                drafter, comme jusqu'à rhel8-b5495 (lignes « results taken » et « how sure the drafter is ») ; même texte
#              - GGML_ROPE_JOIN=0, avec GGML_AMX_ATTN=1 : les rotations avant et après l'attention d'un lot sont des opérations à
#                part, comme jusqu'à rhel8-b5493, au lieu d'être faites dans l'attention, token par token : mêmes résultats au
#                bit près (ROPE et ROPE_BACK, ou ROPE + FLASH_ATTN_EXT + ROPE_BACK, à la lecture)
#              - GGML_HC_PARTS=0 : les hyper-connexions des tokens qui s'écrivent ajoutent leurs dernières valeurs ligne par
#                ligne, comme jusqu'à rhel8-b5492, au lieu de toutes les lignes à la fois ; GGML_SHARE_NORMS=0 : le thread 0
#                calcule seul les normes d'un brouillon, au lieu d'un thread par token. Mêmes résultats au bit près
#                (HC_POST + HC_PROJ, et FUSED_RMS_NORM attn_norm et ffn_norm de la génération)
#              - LLAMA_CKPT_THREADS=1 : un seul thread copie la conversation dans un point de reprise, après chaque lot, au
#                lieu de 8 (« prompt: checkpoint of the conversation after a batch », à la fin du profil)
#              - GGML_SHARE_SLICES=0 laisse le thread 0 additionner seul les experts d'un brouillon, comme jusqu'à
#                rhel8-b5477 : mêmes résultats au bit près (MUL_MULTI_ADD et ADD)
#              - GGML_EXPERT_RUNS=0 coupe chaque expert en un morceau par thread pour les tokens qui s'écrivent, comme
#                jusqu'à rhel8-b5487, au lieu d'une longue suite de lignes par thread : mêmes résultats au bit près
#                (MOE_FUSED_UP_GATE et MUL_MAT_ID de la génération)
#              - GGML_READ_AHEAD=0 : les threads qui attendent ne demandent plus d'avance les poids et les lignes du
#                cache dont ils vont se servir, comme jusqu'à rhel8-b5488 ; mêmes résultats au bit près. Un nombre à la
#                place de 0 : combien de ko par thread au plus (1024 sans rien dire). GGML_AHEAD_EXPERTS=0 : tout
#                sauf les experts, comme jusqu'à rhel8-b5491
#              - hors de la liste, avec GGML_AMX_ATTN=1 : GGML_AMX_ATTN_REUSE=0 fait convertir à chaque token d'un lot
#                toutes les lignes du cache qu'il lit, même celles que le token d'avant avait déjà (FLASH_ATTN_EXT ; le
#                chronométrage dit la part des lignes reprises)
#              - LLAMA_GRAPH_SLOTS=0 ne garde que le dernier graphe, comme jusqu'à rhel8-b5474 : avec le drafter, qui
#                propose un autre nombre de tokens presque à chaque pas, il est alors reconstruit à chaque fois. Sans
#                drafter rien ne change : cette passe ne se fait qu'avec lui
#              - LLAMA_REPLAY_BOUNDARY=0 fait calculer à la couche 20, pendant la lecture d'un prompt, l'attention et
#                les experts de tous les tokens d'un lot, comme jusqu'à rhel8-b5459, au lieu des 256 derniers, les
#                seuls que lisent les couches suivantes ; l'écart grandit avec le contexte (CONTEXTE=100000)
#              - LLAMA_REPLAY_LAST=0 fait calculer les couches 21 à 39 dans chaque lot d'un prompt (pour ses 256
#                derniers tokens), comme jusqu'à rhel8-b5464, au lieu du dernier grand lot seulement ; il faut un
#                texte de plusieurs lots pour voir l'écart
#              Hors de la liste par défaut, la demande des poids en avance se règle aussi :
#              IQK_PREFETCH=<octets>[,<octets>[,<niveau>]] : la distance à laquelle les noyaux demandent les
#              poids (4096 par défaut), une deuxième demande plus loin, vers le cache L2 (0 = aucune), et le
#              niveau de la première (0 = cache L1, par défaut ; 1 = L2 ; 3 = sans passer par L2).
#              IQK_PREFETCH=1024, IQK_PREFETCH=4096,32768 ou IQK_PREFETCH=16384,0,1 par exemple
#              Le réglage du drafter se compare de la même façon : SPEC=dspark:n_max=4,p_min=0.5 par exemple
#              (n_max : la longueur d'un brouillon ; p_min : le drafter coupe un brouillon au premier token
#              dont il est sûr à moins de p_min, 0,75 si rien n'est dit). Ces passes ne se font qu'avec le
#              drafter, et le tableau final dit pour chacune la durée d'un pas et les tokens qu'il donne.
#              PASSAGES=15 propose les passages déjà écrits dans la conversation quand le modèle les récrit (voir
#              deepseek.sh). Cette passe se fait deux fois : après la question courte, où rien ne se répète, et quand
#              le modèle récrit un fichier avec un nom changé (COPIE), chaque fois à côté de sa passe de référence.
#              PASSAGES_MIN=8, avec PASSAGES=15 dans l'environnement : combien de tokens doivent se retrouver (12 par défaut)
#              (VARS="GGML_INDEXER_512=0" n'en essaie qu'un ; VARS= ne mesure que les nombres de threads)
#   MESSAGES   longueurs, en tokens, des messages d'une conversation longue (voir plus haut) ; vide par défaut
#   N_MESSAGES messages de chaque longueur, 4 par défaut. Le chronométrage laisse de côté le premier de chacune
#   ESSAIS     requêtes par passe, 5 par défaut ; LECTURES, lectures d'un texte neuf parmi elles, 3 ;
#              N_PREDICT, tokens produits par requête, 200
#   TEMPERATURE  0 par défaut : le token le plus probable à chaque fois, et le même texte d'une passe à l'autre. Au-dessus,
#              le modèle tire ses tokens au hasard, comme avec la plupart des programmes, et le drafter aussi là où plus de
#              ses tokens sont gardés ainsi (LLAMA_DRAFT_PICK=0 : jamais). Les textes des passes ne sont alors pas les mêmes :
#              il en faut plus (ESSAIS=10 N_PREDICT=600). La ligne « proposés au hasard » compare les deux sur le même texte
#   COPIE      1 = une passe de référence de plus : le modèle récrit un de ces scripts, un nom changé partout, N_COPIE
#              tokens par essai (600 par défaut). Elle se fait d'elle-même quand PASSAGES=... est dans VARS
#   CONTEXTE   taille du texte long en tokens, 16000 par défaut ; CONTEXTE=0 saute les passes au texte long
#   UBATCH     tokens du prompt lus ensemble dans toutes les passes, 2048 par défaut comme deepseek.sh
#   SANS_DRAFTER  0 = seulement les passes avec le drafter (pour comparer ses réglages)
#   DRAFT      le drafter : un chemin, ou un nom de fichier cherché à côté du modèle (celui de
#              ~/.deepseek.conf) ; vide = sans drafter ; par défaut le dspark-*-R8.gguf à côté du modèle,
#              sinon le dspark-*.gguf
# Chaque passe note aussi le début du premier texte produit et son empreinte. Le texte peut différer d'une
# passe à l'autre dès le premier token : il suffit que deux tokens soient presque à égalité et qu'un arrondi
# change. Il doit rester un texte sensé.
#
# Le résultat est écrit dans profil-resultat.txt, dans le dossier où vous lancez le script : c'est ce
# fichier qu'il faut envoyer. Il ne contient ni nom de machine ni nom d'utilisateur, et se termine par
#   - un tableau d'une ligne par passe ;
#   - pour chaque colonne, le nombre de threads le plus rapide et les chiffres des autres, avec le réglage
#     de deepseek.sh qui le donne ;
#   - ce que chaque réglage de VARS change par rapport à la passe de référence.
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
# un thread par cœur physique, puis un par processeur logique si l'hyperthreading en donne davantage
COEURS=$(lscpu -p=core,socket 2>/dev/null | grep -v '^#' | sort -u | wc -l)
[ "$COEURS" -gt 0 ] 2>/dev/null || COEURS=$(nproc)
LOGIQUES=$(nproc)
# le modèle que deepseek.sh charge : M, sinon P (~/.deepseek.conf), sinon celui de 1017
MODEL=${MODEL:-/mnt/ds0/${M:-${P:-DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-R8}}-00001-of-00009.gguf}
# la copie des poids pour l'autre socket : /mnt/ds1 si le modèle y est (deux copies), sinon aucune
if [ -z "${MIRROR+x}" ]; then
    MIRROR=/mnt/ds1
    [ -f "$MIRROR/$(basename "$MODEL")" ] || MIRROR=
fi
# voulue <drafter ou vide> : les threads de deepseek.sh dans ce cas. T (et TB) s'ils sont réglés, sinon un par
# cœur physique, avec ou sans drafter, comme deepseek.sh
voulue() {
    local t=${T:-$COEURS}
    [ -z "${TB:-}" ] || [ "$TB" = "$t" ] || t=$t/$TB
    echo "$t"
}
# les nombres de threads à mesurer : a = a threads, a/b = a pour un token seul et b pour les lots de tokens
if [ -z "${THREADS:-}" ]; then
    THREADS=$COEURS
    [ "$LOGIQUES" -le "$COEURS" ] || THREADS="$COEURS $LOGIQUES"
    # les threads réglés pour deepseek.sh se mesurent aussi
    for v in "$(voulue "")" "$(voulue drafter)"; do
        case " $THREADS " in
            *" $v "*) ;;
            *) THREADS="$v $THREADS" ;;
        esac
    done
fi
# reference <drafter ou vide> : les threads de la passe de référence, ceux de deepseek.sh s'ils sont parmi
# les nombres mesurés, sinon le premier
reference() {
    local v
    v=$(voulue "$1")
    case " $THREADS " in
        *" $v "*) echo "$v" ;;
        *)        echo "${THREADS%% *}" ;;
    esac
}
# en_clair <threads> : « 32 threads », ou « 32 threads et 64 pour les lots de tokens »
en_clair() {
    case $1 in
        */*) echo "${1%%/*} threads et ${1#*/} pour les lots de tokens" ;;
        *)   echo "$1 threads" ;;
    esac
}
# le drafter : en argument, sinon DRAFT, sinon celui qui est rangé à côté du modèle
if [ $# -gt 0 ]; then
    DRAFT=$1
elif [ -z "${DRAFT+x}" ]; then
    DRAFT=
    for f in "$(dirname "$MODEL")"/dspark-*-R8.gguf "$(dirname "$MODEL")"/dspark-*.gguf; do
        if [ -f "$f" ]; then DRAFT=$f; break; fi
    done
fi
# un nom sans dossier, comme dans ~/.deepseek.conf, se cherche à côté du modèle
if [ -n "$DRAFT" ] && [ ! -f "$DRAFT" ] && [ -f "$(dirname "$MODEL")/$DRAFT" ]; then
    DRAFT=$(dirname "$MODEL")/$DRAFT
fi
RAPIDE=${RAPIDE:-0}
if [ "$RAPIDE" = 1 ]; then
    VARS=${VARS-GGML_AMX=0 GGML_AMX_ATTN=1 UBATCH=512}
    ESSAIS=${ESSAIS:-2}
    LECTURES=${LECTURES:-1}
fi
MESSAGES=${MESSAGES:-}
N_MESSAGES=${N_MESSAGES:-4}
if [ -n "$MESSAGES" ]; then
    VARS=${VARS-}
    CONTEXTE=${CONTEXTE:-100000}
    ESSAIS=1
    LECTURES=1
    COPIE=0
fi
VARS=${VARS-GGML_AMX=0 GGML_AMX_ATTN=1 UBATCH=512 UBATCH=4096 GGML_INDEXER_512=0 GGML_FA_ROW_GROUPS=-1 GGML_LAZY_CONCAT=0 GGML_FA_SKIP_MASKED=0 GGML_SHARE_ROWS=0 GGML_HC_PROJ=0 GGML_SERIAL_NODES=0 IQK_PREFETCH=0 GGML_NUMA_BARRIER=0 GGML_INDEXER_PAR=0 GGML_INDEXER_AMX=0 GGML_INDEXER_ROUGH=0 GGML_AMX_EXPERTS=0 GGML_EXPERT_PIECES=32 GGML_AMX_MUL=0 GGML_AMX_MUL=1 GGML_AMX_SHARED_EXPERT=0 GGML_HC_BATCH=0 GGML_HC_JOIN=0 GGML_ROPE_JOIN=0 GGML_HC_PARTS=0 GGML_SHARE_NORMS=0 LLAMA_CKPT_THREADS=1 GGML_SHARE_SLICES=0 GGML_EXPERT_RUNS=0 GGML_READ_AHEAD=0 GGML_AHEAD_EXPERTS=0 LLAMA_GRAPH_SLOTS=0 LLAMA_REPLAY_BOUNDARY=0 LLAMA_REPLAY_LAST=0}
CONTEXTE=${CONTEXTE:-16000}
CTX=${CTX:-131072}
UBATCH=${UBATCH:-2048}
SPEC=${SPEC:-dspark:n_max=4}
PASSAGES=${PASSAGES:-0}
PASSAGES_MIN=${PASSAGES_MIN:-12}
API_KEY=mesure         # clé du serveur que ce script lance pour lui seul, sur 127.0.0.1
PORT=${PORT_MESURE:-8080}
ESSAIS=${ESSAIS:-5}
LECTURES=${LECTURES:-3}
N_PREDICT=${N_PREDICT:-200}
TEMPERATURE=${TEMPERATURE:-0}
[[ $TEMPERATURE =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "TEMPERATURE est un nombre, 0 par défaut."; exit 1; }
N_TIRAGE=0
# tirage <numéro> : la température d'une requête, et au-dessus de 0 un départ du hasard, le même d'une passe à l'autre
tirage() {
    if [[ $TEMPERATURE =~ ^0+(\.0+)?$ ]]; then printf '"temperature":0'; else printf '"temperature":%s,"seed":%d' "$TEMPERATURE" "$1"; fi
}
N_COPIE=${N_COPIE:-600}
case " $VARS " in
    *" PASSAGES="*|*" PASSAGES_MIN="*) COPIE=${COPIE:-1} ;;
    *)              COPIE=${COPIE:-0} ;;
esac
OUT=$PWD/profil-resultat.txt
LOG=/tmp/profil-llama-$$.log

if pgrep -x llama-server > /dev/null; then
    echo "Un llama-server tourne déjà :"
    pgrep -a -x llama-server | cut -c1-160
    echo "Arrêtez-le d'abord (kill <PID>), puis relancez ce script."
    exit 1
fi
[ -x "$IK_DIR/llama-server" ] || { echo "llama-server introuvable dans $IK_DIR"; exit 1; }
[ -z "$DRAFT" ] || [ -f "$DRAFT" ] || { echo "Drafter introuvable : $DRAFT (DRAFT= pour s'en passer)"; exit 1; }
[ -f "$MODEL" ] || { echo "Modèle introuvable : $MODEL (variables MODEL, ou M et P comme pour deepseek.sh). Sur /mnt/ds0 :"; ls /mnt/ds0/*-00001-of-00009.gguf 2>/dev/null || echo "  aucun modèle : lancez deepseek.sh une fois pour le charger"; exit 1; }
for n in $THREADS; do
    [[ $n =~ ^[1-9][0-9]*(/[1-9][0-9]*)?$ ]] || { echo "THREADS=$THREADS : des nombres de threads séparés par des espaces, 32 ou 32/64."; exit 1; }
done
for n in "$ESSAIS" "$LECTURES" "$N_PREDICT" "$N_COPIE"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "ESSAIS, LECTURES, N_PREDICT et N_COPIE sont des nombres, au moins 1."; exit 1; }
done
[ "$LECTURES" -le "$ESSAIS" ] || LECTURES=$ESSAIS
for n in $MESSAGES "$N_MESSAGES"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "MESSAGES est une suite de longueurs en tokens, comme \"30 200 1000\", et N_MESSAGES un nombre."; exit 1; }
done
[ -z "$MESSAGES" ] || [ "$CONTEXTE" -gt 0 ] || { echo "MESSAGES demande un texte long : CONTEXTE=100000 par exemple."; exit 1; }
IK_DIR=$(cd "$IK_DIR" && pwd)

PID=
arreter() {
    if [ -n "$PID" ]; then
        kill "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
        PID=
    fi
}
# conclure : ce que le tableau dit, pour n'avoir rien à y chercher. Les colonnes d'une ligne : 1 threads,
# 2 drafter, 3 contexte, 4 réglage changé, 6 lecture, 7 sortie.
conclure() {
    printf '%s\n' "${RESUME[@]}" | awk '
        function nombre(x) { return x ~ /^[0-9]+(\.[0-9]+)?$/ }
        function ecart(a, b) { return sprintf("%+.1f %%", 100*(a - b)/b) }
        # retenir : un chiffre de plus pour ce cas, et le plus haut
        function retenir(cas, t, v) {
            if (!nombre(v)) return
            if (!(cas in n)) ordre[++nc] = cas
            n[cas]++
            threads[cas, n[cas]] = t
            chiffre[cas, n[cas]] = v
            if (n[cas] == 1 || v + 0 > haut[cas] + 0) { haut[cas] = v; qui[cas] = t }
        }
        { ligne[NR] = $0 }
        $4 == "-" {
            mode = ($2 == "oui" ? "avec le drafter" : "sans drafter")
            if ($3 == "court") {
                retenir(mode ", question courte, tokens/s produits", $1, $7)
            } else if ($3 == "copie") {
                retenir(mode ", fichier récrit, tokens/s produits", $1, $7)
            } else {
                retenir(mode ", texte long, tokens/s lus", $1, $6)
                retenir(mode ", après le texte long, tokens/s produits", $1, $7)
            }
            ref_lecture[$1, $2, $3] = $6
            ref_sortie[$1, $2, $3] = $7
        }
        END {
            titre = 0
            for (i = 1; i <= nc; i++) {
                cas = ordre[i]
                if (n[cas] < 2) continue
                if (!titre) {
                    print ""
                    print "=== le plus rapide des nombres de threads, colonne par colonne (passes sans réglage changé)"
                    titre = 1
                }
                autres = ""
                for (j = 1; j <= n[cas]; j++) {
                    if (threads[cas, j] == qui[cas]) continue
                    autres = autres (autres == "" ? "" : ", ") chiffre[cas, j] " avec " threads[cas, j]
                }
                printf "%s : %s avec %s threads (%s)\n", cas, haut[cas], qui[cas], autres
            }
            if (titre) {
                print "a/b : a threads pour un token seul, b pour les lots de tokens."
                print "Pour que deepseek.sh prenne un de ces nombres : T=a dans ~/.deepseek.conf, et TB=b pour a/b."
            }
            titre = 0
            for (i = 1; i <= NR; i++) {
                split(ligne[i], f, " ")
                if (f[4] == "-") continue
                cle = f[1] SUBSEP f[2] SUBSEP f[3]
                if (!(cle in ref_sortie)) continue
                lecture = (nombre(f[6]) && nombre(ref_lecture[cle]))
                sortie = (nombre(f[7]) && nombre(ref_sortie[cle]))
                if (!lecture && !sortie) continue
                if (!titre) {
                    print ""
                    print "=== un réglage changé à la fois, à côté de la passe de référence (mêmes threads, même contexte)"
                    titre = 1
                }
                printf "%s, %s%s :", f[4], (f[2] == "oui" ? "avec le drafter" : "sans drafter"),
                    (f[3] == "copie" ? ", fichier récrit" : (f[3] == "court" ? ", question courte" : ""))
                if (lecture) printf " lu à %s au lieu de %s (%s)", f[6], ref_lecture[cle], ecart(f[6], ref_lecture[cle])
                if (lecture && sortie) printf " ;"
                if (sortie) printf " produit à %s au lieu de %s (%s)", f[7], ref_sortie[cle], ecart(f[7], ref_sortie[cle])
                printf "\n"
            }
        }'
}

# à la fin, ou à l'arrêt par Ctrl+C : le serveur s'arrête et le résumé des passes faites s'écrit
RESUME=()
finir() {
    arreter
    [ ${#RESUME[@]} -gt 0 ] || return 0
    {
        echo ""
        echo "=== résumé, une ligne par passe"
        echo "lus : tokens du texte long ; lecture : tokens/s lus, moyenne des lectures ; sortie : tokens/s produits,"
        echo "moyenne, plus bas et plus haut des essais ; draft : part acceptée des tokens du drafter sur la passe ;"
        echo "ms/pas : durée d'un pas du drafter (sa proposition et la vérification) ; tok/pas : tokens produits par pas."
        echo "Avec le drafter, sortie = 1000 x tok/pas / ms/pas. threads a/b : a pour un token seul, b pour les lots."
        printf '%7s  %-7s  %-8s  %-30s  %6s  %8s  %7s  %7s  %7s  %5s  %7s  %7s\n' threads drafter contexte variante lus lecture sortie min max draft ms/pas tok/pas
        printf '%s\n' "${RESUME[@]}"
        conclure
    } | tee -a "$OUT"
    RESUME=()
}
trap finir EXIT
trap 'echo ""; echo "== Arrêt demandé."; exit 130' INT TERM

# dire <texte> : à l'écran et dans le fichier de résultat
dire() { echo "$@" | tee -a "$OUT"; }

# les passes : la référence de chaque cas, puis les autres nombres de threads, puis les réglages
DRAFTERS=("")
NOM_DRAFT=aucun
if [ -n "$DRAFT" ]; then
    # SANS_DRAFTER=0 : seulement les passes avec le drafter
    [ "${SANS_DRAFTER:-1}" != 0 ] || DRAFTERS=()
    DRAFTERS+=("$DRAFT")
    NOM_DRAFT=$(basename "$DRAFT")
fi
# -1 : un fichier que le modèle récrit
CONTEXTES="0"
[ "$CONTEXTE" -le 0 ] || CONTEXTES="0 $CONTEXTE"
[ -z "$MESSAGES" ] || CONTEXTES=$CONTEXTE
# contextes_de <réglage> : où ce réglage se mesure
contextes_de() {
    case $1 in
        PASSAGES=*|PASSAGES_MIN=*) echo "0 -1" ;;
        *)          echo "${CONTEXTES##* }" ;;
    esac
}
# un réglage qui ne joue qu'avec le drafter (SPEC=..., LLAMA_GRAPH_SLOTS=0) ne se mesure qu'avec lui : une passe, et aucune sans drafter
N_VARS=0
for var in $VARS; do
    for draft in "${DRAFTERS[@]}"; do
        case $var in
            SPEC=*|LLAMA_GRAPH_SLOTS=*) [ -n "$draft" ] || continue ;;
        esac
        N_VARS=$((N_VARS + $(set -- $(contextes_de "$var"); echo $#)))
    done
done
N_THREADS=$(set -- $THREADS; echo $#)
N_COPIES=$(( COPIE == 1 ? ${#DRAFTERS[@]} : 0 ))   # les passes de référence où un fichier est récrit
N_PASSES=$(( ${#DRAFTERS[@]} * N_THREADS * $(set -- $CONTEXTES; echo $#) + N_COPIES + N_VARS ))
# durée : par passe le chargement et les essais (20 tokens/s), plus les lectures du texte long (250 tokens/s)
S_COURTE=$(( 40 + ESSAIS*N_PREDICT/20 ))
S_LONGUE=$(( S_COURTE + LECTURES*CONTEXTE/250 ))
if [ "$CONTEXTE" -gt 0 ]; then
    S_TOTAL=$(( ${#DRAFTERS[@]} * N_THREADS*(S_COURTE + S_LONGUE) + N_VARS*S_LONGUE ))
else
    S_TOTAL=$(( N_PASSES*S_COURTE ))
fi
S_TOTAL=$(( S_TOTAL + N_COPIES*(40 + ESSAIS*(N_COPIE/20 + 8)) ))
[ -z "$MESSAGES" ] || S_TOTAL=$(( N_PASSES*(60 + CONTEXTE/250 + 5*N_MESSAGES*$(set -- $MESSAGES; echo $#)) ))
if [ "$S_TOTAL" -ge 5400 ]; then
    DUREE="$(( (S_TOTAL + 900)/1800 / 2 )) h$([ $(( (S_TOTAL + 900)/1800 % 2 )) -eq 1 ] && echo " 30" || true)"
else
    DUREE="$(( (S_TOTAL + 150)/300 * 5 )) minutes"
fi

{
    echo "=== machine"
    "$IK_DIR/llama-server" --version 2>&1 | head -1
    lscpu | grep -E "^(Model name|Socket|Core|Thread)" || true
    # ce dont dépendent les prochaines optimisations : AMX (noyau et processeur), pages de 2 Mo du RAM disk
    echo "noyau : $(uname -r) ; instructions : $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' |
        grep -E '^(amx_.*|avx512_(vnni|bf16|fp16)|avx_vnni)$' | tr '\n' ' ')"
    echo "RAM disk du modèle : $(findmnt -n -o OPTIONS -T "$MODEL" 2>/dev/null || echo inconnu)"
    grep -E "^(ShmemHugePages|ShmemPmdMapped)" /proc/meminfo | tr -s ' ' | paste -sd ';' || true
    echo "threads : $THREADS ; drafter : $NOM_DRAFT ; texte long : $CONTEXTE tokens ; lots de $UBATCH tokens"
    echo "passes de référence : $(reference "") threads sans drafter$([ -z "$DRAFT" ] || echo ", $(reference "$DRAFT") avec")"
    echo "essais par passe : $ESSAIS, dont $LECTURES lectures d'un texte neuf ; réglages : ${VARS:-aucun}"
} > "$OUT" 2>&1
echo "== Résultat dans $OUT"
if [ -n "$MESSAGES" ]; then
    echo "messages de $MESSAGES tokens dans une conversation longue, $N_MESSAGES de chaque longueur" >> "$OUT"
    echo "== $N_PASSES passe(s), environ $DUREE : threads $THREADS, drafter $NOM_DRAFT, messages de $MESSAGES tokens"
else
    echo "== $N_PASSES passes, environ $DUREE : threads $THREADS, drafter $NOM_DRAFT, $ESSAIS essais par passe"
fi
[ "$RAPIDE" = 1 ] || [ "$S_TOTAL" -lt 2400 ] || echo "   (RAPIDE=1 : la version courte ; Ctrl+C écrit le résumé des passes faites)"

# les sujets des essais, la question et le titre : l'essai i prend le sujet i, puis on recommence au premier.
# Le premier est celui de toutes les mesures faites jusqu'à rhel8-b5374.
SUJETS=("the history of Paris" "how a steam engine works" "the life of a honey bee" "the rules of chess"
        "the making of bread" "the water cycle" "the building of a cathedral" "the travels of Marco Polo")
TITRES=("The History of Paris" "How a Steam Engine Works" "The Life of a Honey Bee" "The Rules of Chess"
        "The Making of Bread" "The Water Cycle" "The Building of a Cathedral" "The Travels of Marco Polo")

# les essais où un fichier est récrit : le script, le nom à changer et le nouveau
COPIES_DE=("mesure.sh MODEL MODEL_FILE" "drafter.sh IK_DIR VERSION_DIR" "harness.sh SERVEUR SERVER_URL"
           "recompresser.sh NEW NEW_FILE" "charger-deepseek.sh DRAFT DRAFT_FILE")
# recrire <essai> : la demande de cet essai, déjà échappée pour JSON. Le texte du script à partir de ses réglages.
recrire() {
    local fichier ancien nouveau
    read -r fichier ancien nouveau <<< "${COPIES_DE[$(( ($1 - 1) % ${#COPIES_DE[@]} ))]}"
    printf 'Here is the file %s:\\n\\n```bash\\n' "$fichier"
    awk '/^set -e/ { ici = 1 } ici && ++n <= 110' "$ICI/$fichier" | sed 's/\\/\\\\/g; s/"/\\"/g; s/\t/\\t/g' | awk '{ printf "%s\\n", $0 }'
    printf '```\\n\\nThe same file, with the variable %s renamed to %s everywhere and nothing else changed:\\n\\n```bash\\n' "$ancien" "$nouveau"
}

# remplir <tokens> : un texte d'à peu près cette longueur, en paragraphes numérotés (85 tokens environ chacun),
# déjà échappé pour JSON
remplir() {
    local n=$1 i=1
    while [ $((i*85)) -le "$n" ]; do
        printf 'Note %d. The archive of the city keeps the registers of the guilds, the maps of the river and the letters of the merchants who crossed the bridge every morning before the market opened. Each volume was copied by hand, checked against the older one and stored on the upper floor, away from the damp of the cellars.\\n\\n' "$i"
        i=$((i+1))
    done
}

# message <longueur> <numéro> : un message d'à peu près tant de tokens, déjà échappé pour JSON. Des notes de 85
# tokens environ, toutes différentes, puis une question.
message() {
    local n=$(( ($1 - 25)/85 )) i
    printf '\\n\\n'
    for i in $(seq 1 "$n"); do
        printf 'Entry %d of day %d. The mill on the north bank ground %d sacks of barley, the ferry carried %d passengers, and the clerk wrote down the price of salt, of rope and of candles before the council met. A cart lost a wheel near the old gate, so the baker opened late, and the lamps on the quay were lit an hour after sunset because of the wind.\\n\\n' \
            "$i" "$2" "$((40 + (i*37 + $2*11)%90))" "$((15 + (i*53 + $2*29)%200))"
    done
    printf 'Question %d: what should the clerk of day %d write down next? Answer in one sentence.\\n\\nAnswer:' "$2" "$2"
}

# chiffre <réponse du serveur> <nom> : la valeur de ce nom dans la réponse, 0 si elle n'y est pas
chiffre() {
    local v
    v=$(echo "$1" | grep -o "\"$2\":[0-9.]*" | head -1 | cut -d: -f2 || true)
    echo "${v:-0}"
}

# converser <tokens de texte> : la passe de MESSAGES. Remplit lu et lectures (le texte long) et valeurs (les
# tokens/s produits), comme les essais des autres passes.
converser() {
    local dialogue=/tmp/profil-dialogue-$$.txt demande=/tmp/profil-invite-$$.json longueur j m=0 rep texte total lignes points
    local pn pm gn gm avant hors
    N_TIRAGE=0
    # suite <tokens à produire> : envoie toute la conversation, met la réponse dans rep, à la suite de la conversation, et le temps dans total
    suite() {
        N_TIRAGE=$((N_TIRAGE + 1))
        { printf '{"prompt":"'; cat "$dialogue"; printf '","n_predict":%d,%s,"cache_prompt":true}' "$1" "$(tirage "$N_TIRAGE")"; } > "$demande"
        rep=$(curl -s -w '\nDUREE %{time_total}\n' "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" \
                -H "Authorization: Bearer $API_KEY" -d @"$demande" || true)
        total=$(echo "$rep" | sed -n 's/^DUREE //p' | tr ',' '.')
        texte=$(echo "$rep" | grep -o '"content":"\(\\.\|[^"\\]\)*"' | head -1 | cut -c12- | sed 's/"$//' || true)
        printf '%s' "$texte" >> "$dialogue"
    }
    { printf 'Volume 1.\\n\\n'; remplir "$1"; printf 'Question 0: what does the archive of the city keep? Answer in one sentence.\\n\\nAnswer:'; } > "$dialogue"
    suite 24
    if [ -z "$texte" ]; then
        dire "texte lu : pas de réponse"
        rm -f "$dialogue" "$demande"
        return 0
    fi
    lu=$(chiffre "$rep" prompt_n)
    lectures+=("$(chiffre "$rep" prompt_per_second)")
    dire "texte lu : $lu tokens, $(printf '%.1f' "${lectures[0]}") tokens/s"
    dire "réponse : $(echo "$texte" | cut -c1-150)"
    for longueur in $MESSAGES; do
        local tout=()
        for j in $(seq 1 "$N_MESSAGES"); do
            m=$((m + 1))
            message "$longueur" "$m" >> "$dialogue"
            lignes=$(wc -l < "$LOG")
            suite 24
            if [ -z "$texte" ]; then
                dire "message $m : pas de réponse"
                continue
            fi
            pn=$(chiffre "$rep" prompt_n); pm=$(chiffre "$rep" prompt_ms); gn=$(chiffre "$rep" predicted_n); gm=$(chiffre "$rep" predicted_ms)
            read -r avant hors <<< "$(awk -v t="$total" -v p="$pm" -v g="$gm" 'BEGIN { printf "%.0f %.0f", 1000*t - g, 1000*t - g - p }')"
            # ce que le journal du serveur dit des points de reprise pendant ce message
            points=$(tail -n +"$((lignes + 1))" "$LOG" | awk '
                /created context checkpoint/  { f++; if (match($0, /took *[0-9.]+/)) { split(substr($0, RSTART, RLENGTH), a, " "); fm += a[2] } }
                /restored context checkpoint/ { r++; if (match($0, /took *[0-9.]+/)) { split(substr($0, RSTART, RLENGTH), a, " "); rm += a[2] } }
                END { printf "%d fait(s) en %.0f ms, %d repris en %.0f ms", f, fm, r, rm }')
            dire "message $m, $longueur tokens environ : $pn lus en $(printf '%.0f' "$pm") ms ; $avant ms avant le premier token, dont $hors hors de la lecture ;" \
                 "$gn produits ; points de reprise : $points"
            tout+=("$pn $pm $avant $hors")
            valeurs+=("$(chiffre "$rep" predicted_per_second)")
        done
        [ ${#tout[@]} -eq 0 ] || dire "messages de $longueur tokens environ, moyenne : $(printf '%s\n' "${tout[@]}" |
            awk '{ n += $1; l += $2; a += $3; h += $4 } END { printf "%.0f lus en %.0f ms ; %.0f ms avant le premier token, dont %.0f hors de la lecture", n/NR, l/NR, a/NR, h/NR }')"
    done
    rm -f "$dialogue" "$demande"
}

# resumer <threads> <drafter ou vide> <contexte> <réglage> <tokens lus> <lecture> <sortie> <min> <max> <acceptés>
# <ms par pas> <tokens par pas> : la ligne de la passe dans le tableau final
resumer() {
    RESUME+=("$(printf '%7s  %-7s  %-8s  %-30s  %6s  %8s  %7s  %7s  %7s  %5s  %7s  %7s' "$1" "$([ -n "$2" ] && echo oui || echo non)" \
        "$([ "$3" -gt 0 ] && echo long || { [ "$3" -lt 0 ] && echo copie || echo court; })" "${4:--}" "$5" "$6" "$7" "$8" "$9" "${10}" "${11:--}" "${12:--}")")
}

# stats <valeurs> : moyenne, plus bas, plus haut, nombre
stats() {
    printf '%s\n' "$@" | awk 'NR == 1 { mn = $1; mx = $1 } { s += $1; if ($1 < mn) mn = $1; if ($1 > mx) mx = $1 }
                              END { printf "%.2f %.2f %.2f %d", s/NR, mn, mx, NR }'
}

N_PASSE=0
# passe <threads, a ou a/b> <drafter ou vide> <tokens de texte avant la question, 0, ou -1 : un fichier récrit>
#       [VARIABLE=valeur]
passe() {
    local t=$1 draft=$2 contexte=$3 var=${4:-} pret=0 v i rep texte invite
    local lu="-" lecture="-" moyenne="-" accepte="-" ms_pas="-" tok_pas="-"
    local s pn pm stat pas gen acc dur tok_total=0 ms_total=0
    N_PASSE=$((N_PASSE + 1))
    local args=(-m "$MODEL" -t "${t%%/*}" -c "$CTX" -cram 100000 --jinja --swa-compress
                --api-key "$API_KEY" --host 127.0.0.1 --port "$PORT")
    # a/b : b threads pour les lots de plusieurs tokens
    case $t in
        */*) args+=(-tb "${t#*/}") ;;
    esac
    [ -z "$MIRROR" ] || args+=(--numa-mirror "$MIRROR")
    # des fichiers découpés par llama-numa-split (COPIES=shard de deepseek.sh) ne se lisent qu'avec --numa-shard
    [ -z "$MIRROR" ] || [ ! -e "$MODEL.ikshard" ] || args+=(--numa-shard)
    # le réglage du drafter : celui de SPEC, ou d'un SPEC=<réglage> parmi les réglages
    local spec=$SPEC
    case $var in
        SPEC=*) spec=${var#SPEC=} ;;
    esac
    # les passages déjà écrits, proposés avant le drafter : PASSAGES, ou un PASSAGES=<n> parmi les réglages
    local passages=$PASSAGES passages_min=$PASSAGES_MIN
    case $var in
        PASSAGES=*)     passages=${var#PASSAGES=} ;;
        PASSAGES_MIN=*) passages_min=${var#PASSAGES_MIN=} ;;
    esac
    [ "$passages" = 0 ] || args+=(--spec-type "copy:n_max=$passages,ngram_size_n=$passages_min")
    [ -z "$draft" ]  || args+=(-md "$draft" --spec-type "$spec")
    # la taille des lots du prompt, une option du serveur : celle de UBATCH, ou d'un UBATCH=<n> parmi les réglages
    v=$UBATCH
    case $var in
        UBATCH=*) v=${var#UBATCH=} ;;
    esac
    args+=(-b "$((v > 2048 ? v : 2048))" -ub "$v")

    dire ""
    echo "== passe $N_PASSE sur $N_PASSES"
    if [ "$contexte" -gt 0 ]; then
        dire "=== $(en_clair "$t"), drafter : $([ -n "$draft" ] && echo "$NOM_DRAFT" || echo aucun), contexte long${var:+, $var}"
    elif [ "$contexte" -lt 0 ]; then
        dire "=== $(en_clair "$t"), drafter : $([ -n "$draft" ] && echo "$NOM_DRAFT" || echo aucun), fichier récrit${var:+, $var}"
    else
        dire "=== $(en_clair "$t"), drafter : $([ -n "$draft" ] && echo "$NOM_DRAFT" || echo aucun)${var:+, $var}"
    fi
    ( cd "$IK_DIR" && exec env GGML_PROFILE=1 $var numactl --interleave=all ./llama-server "${args[@]}" > "$LOG" 2>&1 ) &
    PID=$!
    echo "   serveur lancé (PID $PID), chargement..."
    for i in $(seq 1 300); do
        if ! kill -0 "$PID" 2>/dev/null; then
            dire "Le serveur s'est arrêté pendant le chargement. Fin du journal :"
            tail -5 "$LOG" | tee -a "$OUT"
            PID=
            resumer "$t" "$draft" "$contexte" "$var" "-" "-" "échec" "-" "-" "-"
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
        resumer "$t" "$draft" "$contexte" "$var" "-" "-" "échec" "-" "-" "-"
        return 1
    fi

    # la requête passe par un fichier : un texte long ne tient pas sur une ligne de commande
    invite=/tmp/profil-invite-$$.json
    local valeurs=() lectures=() k l mini="-" maxi="-" n essais=$ESSAIS
    if [ -n "$MESSAGES" ]; then
        essais=0
        converser "$contexte"
    fi
    for i in $(seq 1 "$essais"); do
        # après le texte long, les LECTURES premiers essais lisent chacun un texte neuf : sa première ligne
        # change, le serveur ne retrouve donc rien dans son cache. Les essais suivants reprennent le dernier.
        k=$(( i < LECTURES ? i : LECTURES ))
        s=$(( (i - 1) % ${#SUJETS[@]} ))
        {
            printf '{"prompt":"'
            if [ "$contexte" -gt 0 ]; then
                printf 'Volume %d.\\n\\n' "$k"
                remplir "$contexte"
            fi
            if [ "$contexte" -lt 0 ]; then
                recrire "$i"
            else
                printf 'Write a long essay about %s.\\n\\n' "${SUJETS[$s]}"
            fi
            # after a long text, the title of the essay: without it the model goes on with the text
            [ "$contexte" -le 0 ] || printf '# %s\\n\\n' "${TITRES[$s]}"
            printf '","n_predict":%d,%s,"cache_prompt":true}' "$([ "$contexte" -lt 0 ] && echo "$N_COPIE" || echo "$N_PREDICT")" "$(tirage "$i")"
        } > "$invite"
        rep=$(curl -s "http://127.0.0.1:$PORT/completion" -H "Content-Type: application/json" -H "Authorization: Bearer $API_KEY" \
                -d @"$invite" || true)
        v=$(echo "$rep" | grep -o '"predicted_per_second":[0-9.]*' | cut -d: -f2 || true)
        # pour la durée d'un pas du drafter : les tokens produits et le temps passé à les produire, sur la passe
        pn=$(echo "$rep" | grep -o '"predicted_n":[0-9]*' | head -1 | cut -d: -f2 || true)
        pm=$(echo "$rep" | grep -o '"predicted_ms":[0-9.]*' | head -1 | cut -d: -f2 || true)
        if [ -n "$pn" ] && [ -n "$pm" ]; then
            tok_total=$((tok_total + pn))
            ms_total=$(awk -v a="$ms_total" -v b="$pm" 'BEGIN { printf "%.3f", a + b }')
        fi
        if [ "$contexte" -gt 0 ] && [ "$i" -le "$LECTURES" ]; then
            lu=$(echo "$rep" | grep -o '"prompt_n":[0-9]*' | head -1 | cut -d: -f2 || true)
            l=$(echo "$rep" | grep -o '"prompt_per_second":[0-9.]*' | head -1 | cut -d: -f2 || true)
            if [ -n "$l" ]; then
                dire "texte lu : ${lu:-?} tokens, $(printf '%.1f' "$l") tokens/s"
                lectures+=("$l")
            else
                dire "texte lu : pas de réponse"
            fi
            lu=${lu:-?}
        fi
        if [ -z "$v" ]; then
            dire "essai $i : pas de réponse"
        else
            texte=${SUJETS[$s]}
            [ "$contexte" -ge 0 ] || texte=${COPIES_DE[$(( (i - 1) % ${#COPIES_DE[@]} ))]%% *}
            dire "essai $i : $(printf '%.2f' "$v") tokens/s ($texte), ${pn:-?} tokens"
            valeurs+=("$v")
        fi
        if [ "$i" = 1 ]; then
            # le premier texte produit : le même d'une passe à l'autre si le calcul est le même
            texte=$(echo "$rep" | grep -o '"content":"\(\\.\|[^"\\]\)*"' | head -1 | cut -c12- | sed 's/"$//' || true)
            dire "texte : $(echo "$texte" | cut -c1-150)"
            dire "empreinte du texte : $(echo "$texte" | md5sum | cut -c1-12)"
        fi
    done
    if [ ${#lectures[@]} -gt 0 ]; then
        read -r lecture mini maxi n <<< "$(stats "${lectures[@]}")"
        dire "lecture, moyenne sur $n essais : $lecture tokens/s (de $mini à $maxi)"
        lecture=$(printf '%.1f' "$lecture")
    fi
    mini="-"; maxi="-"
    if [ ${#valeurs[@]} -gt 0 ]; then
        read -r moyenne mini maxi n <<< "$(stats "${valeurs[@]}")"
        dire "moyenne sur $n essais : $moyenne tokens/s (de $mini à $maxi)"
    else
        moyenne="échec"
    fi

    # Les pages de 2 Mo du RAM disk ne servent que si le serveur les a prises entières (ShmemPmdMapped) et non
    # par morceaux de 4 ko : cela ne se lit que pendant qu'il tourne, une fois les poids parcourus.
    if [ -z "${PAGES_DITES:-}" ]; then
        PAGES_DITES=1
        dire "pages du modèle, serveur en marche : $(grep -E '^(ShmemHugePages|ShmemPmdMapped)' /proc/meminfo | tr -s ' ' | paste -sd ';')"
    fi
    arreter   # le tableau est écrit à l'arrêt du serveur
    local proposeurs=()
    [ "$passages" = 0 ] || proposeurs+=(copy)
    [ -z "$draft" ] || proposeurs+=("${spec%%:*}")
    grep "draft acceptance rate" "$LOG" | tail -1 >> "$OUT" || true
    for v in ${proposeurs[@]+"${proposeurs[@]}"}; do
        grep "statistics $v:" "$LOG" | tail -1 >> "$OUT" || true
    done
    if v=$(grep -o "statistics draft: .*" "$LOG" | tail -1) && [ -n "$v" ]; then
        # "<n> proposed tokens checked above temperature 0: <a>% kept with the most likely one each time, <b>% as proposed"
        dire "$(echo "$v" | sed -n 's/^statistics draft: \([0-9]*\)[^:]*: \([0-9.]*\)%[^,]*, \([0-9.]*\)%.*/proposés au hasard : \1 tokens vérifiés, \3 % gardés ; \2 % si le drafter proposait toujours le plus probable/p')"
    fi
    if [ ${#proposeurs[@]} -gt 0 ]; then
        accepte=$(grep -o "draft acceptance rate = [0-9.]*" "$LOG" | tail -1 | awk '{ printf "%.0f%%", 100*$NF }' || true)
        accepte=${accepte:--}
        # Sur toute la passe : les pas du drafter, ce qu'ils durent et ce qu'ils donnent. Les tokens/s en sont le
        # quotient ; la durée d'un pas tient au réglage, les tokens par pas à ce que le modèle accepte du texte.
        # Avec PASSAGES, un pas est celui des passages ou celui du drafter : les deux s'ajoutent.
        pas=0; gen=0; acc=0; dur=0
        local fois proposes acceptes temps
        for v in "${proposeurs[@]}"; do
            stat=$(grep "statistics $v:" "$LOG" | tail -1 || true)
            # dur(b,g,a) : le deuxième temps est celui qu'il a mis à proposer
            read -r fois proposes acceptes temps <<< "$(echo "$stat" | sed -n 's/.*#gen drafts = \([0-9]*\),.*#gen tokens = \([0-9]*\), #acc tokens = \([0-9]*\).*dur(b,g,a) = [0-9.]*, \([0-9.]*\),.*/\1 \2 \3 \4/p')"
            pas=$((pas + ${fois:-0})); gen=$((gen + ${proposes:-0})); acc=$((acc + ${acceptes:-0}))
            dur=$(awk -v a="$dur" -v b="${temps:-0}" 'BEGIN { printf "%.3f", a + b }')
            [ ${#proposeurs[@]} -lt 2 ] ||
                dire "$([ "$v" = copy ] && echo "passages déjà écrits" || echo "drafter") : ${fois:-0} fois, ${proposes:-0} tokens proposés, ${acceptes:-0} acceptés"
        done
        if [ "${pas:-0}" -gt 0 ] && [ "$tok_total" -gt 0 ]; then
            ms_pas=$(awk -v m="$ms_total" -v p="$pas" 'BEGIN { printf "%.1f", m/p }')
            tok_pas=$(awk -v n="$tok_total" -v p="$pas" 'BEGIN { printf "%.2f", n/p }')
            [ "${gen:-0}" -le 0 ] || accepte=$(awk -v a="${acc:-0}" -v g="$gen" 'BEGIN { printf "%.0f%%", 100*a/g }')
            dire "drafter : $pas pas de $ms_pas ms$(awk -v d="${dur:-0}" -v p="$pas" 'BEGIN { if (d > 0) printf " dont %.1f pour proposer", d/p }') ;" \
                 "par pas $(awk -v g="${gen:-0}" -v a="${acc:-0}" -v p="$pas" 'BEGIN { printf "%.2f tokens proposés, %.2f acceptés", g/p, a/p }')" \
                 "($accepte), $tok_pas produits"
        fi
    fi
    resumer "$t" "$draft" "$contexte" "$var" "$lu" "$lecture" "$moyenne" "$mini" "$maxi" "$accepte" "$ms_pas" "$tok_pas"
    if grep -q "^ggml_profile:" "$LOG"; then
        grep "^ggml_profile:" "$LOG" >> "$OUT"
        echo "   chronométrage enregistré"
    else
        dire "Pas de chronométrage dans le journal : cette version est-elle assez récente ?"
    fi
    rm -f "$LOG" "$invite"
}

# une passe qui échoue n'empêche pas les suivantes
# 1. la passe de référence de chaque cas : ce que deepseek.sh lance
for draft in "${DRAFTERS[@]}"; do
    for contexte in $CONTEXTES; do
        passe "$(reference "$draft")" "$draft" "$contexte" || true
    done
    [ "$COPIE" != 1 ] || passe "$(reference "$draft")" "$draft" -1 || true
done
# 2. les autres nombres de threads
for t in $THREADS; do
    for draft in "${DRAFTERS[@]}"; do
        [ "$t" != "$(reference "$draft")" ] || continue
        for contexte in $CONTEXTES; do
            passe "$t" "$draft" "$contexte" || true
        done
    done
done
# 3. un réglage changé à la fois, après le texte long (la question courte si CONTEXTE=0 ; PASSAGES, voir contextes_de)
for var in $VARS; do
    for draft in "${DRAFTERS[@]}"; do
        case $var in
            SPEC=*|LLAMA_GRAPH_SLOTS=*) [ -n "$draft" ] || continue ;;
        esac
        for contexte in $(contextes_de "$var"); do
            passe "$(reference "$draft")" "$draft" "$contexte" "$var" || true
        done
    done
done

finir
echo "== Terminé. Envoyez le fichier $OUT"
