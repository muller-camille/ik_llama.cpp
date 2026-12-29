since: rhel8-b5450

- `profil.sh` measures the model `deepseek.sh` loads: `M`, else `P`, from `~/.deepseek.conf`. It looked for the 1017 model on `/mnt/ds0` whatever the setting, and stopped at once on a server set up for 1214 (`MODEL=` on the command line did the same until now). When the file is missing it lists the models on `/mnt/ds0`.
