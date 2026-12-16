# Estado del banco de pruebas simulado INOUT (para retomar)

Última actualización: 2026-12-16.

## 1. Objetivo

Banco de secuencias simuladas con ground truth absoluto para validar el método INOUT (localización
interior/exterior con LiDAR + GNSS). El robot es un Summit XL en `urjc_campus_scan.world` (Gazebo). Cada secuencia
tiene LiDAR, IMU, odometría, GT absoluto, etiquetas in/covered/out y el GNSS de `gnss_sim` (modelo del ZED-F9P).

**Decisiones del usuario:**
- se planifican 100 secuencias;
- primero se genera un **piloto de 20** (`bench/plan/pilot.txt`), que el usuario comentará;
- el resto, y las mejoras de realismo (interferencia, antena, vegetación por fecha, etc.), cuando el usuario
  aporte nuevas grabaciones reales.

## 2. Repositorios y rutas

| qué | dónde |
|---|---|
| Banco (planificador, lanzador, post-proceso, resumen) | `~/inout_ws/src/inout_sim/bench/` → `github.com/midemig/inout_sim`, rama `campus-scan-world` |
| Seguidor de ruta, launch del Summit | `~/inout_ws/src/inout_sim/inout_sim/route_follower.py`, `launch/campus_summit.launch.py` |
| Mundo Gazebo | `~/inout_ws/src/urjc_campus_world` → fork público `midemig/urjc_campus_world`, rama `building-3-scan` (remote `midemig`) |
| Simulador GNSS | `~/gnss_sim_ws/src/gnss_sim` → `github.com/midemig/gnss_sim` (privado, `main`); estado en `docs/PROGRESS.md` |
| Python del simulador | `~/gnss_sim_ws/.venv` (Py 3.14, `--system-site-packages`; open3d, rosbags, mcap) |
| Secuencias generadas | `~/inout_data/bench/seq_XXX/` (no van al repo); logs en `~/inout_data/bench/logs/` |

ROS 2 Rolling: `source /opt/ros/rolling/setup.bash && source ~/inout_ws/install/setup.bash`. `inout_sim` **no**
está instalado con symlink, así que tras tocar `route_follower.py` hay que hacer
`colcon build --packages-select inout_sim`.

## 3. Cómo se usa

Uso detallado en [`bench/README.md`](../bench/README.md). Resumen:

```bash
# planificar (o re-planificar conservando las rutas válidas)
cd ~/inout_ws/src/inout_sim/bench
PYTHONPATH=~/gnss_sim_ws/src/gnss_sim/gnss_sim_core ~/gnss_sim_ws/.venv/bin/python plan_bench.py --keep-valid
# generar (salta las ya hechas, es decir, las que tienen meta.yaml)
source /opt/ros/rolling/setup.bash && source ~/inout_ws/install/setup.bash
python3 run_bench.py --jobs 2                  # piloto (pilot.txt); --seqs seq_XXX ... para otras
# resumen por secuencia y clase
~/gnss_sim_ws/.venv/bin/python summarize.py   # escribe ~/inout_data/bench/summary.md
```

## 4. Estado del piloto (20 secuencias)

- **Terminadas y correctas (19)**: 001, 002, 011, 012, 021, 022, 033, 034, 045, 046, 056, 065, 066, 073, 083,
  089, 094, y, en curso al escribir esto, 055 y 093. Comprobar `~/inout_data/bench/run_retry.log`.
- **Falla: seq_074** (categoría H, fachadas). Con la ruta nueva el robot vuelve a quedarse atascado junto al
  pilar de la puerta este.
  - Posición: `ROUTE STUCK at (9.87, 55.49)`, índice 33 de 1792. El pilar del edificio escaneado ocupa
    x 10.2–10.4, y 55.6–56.4.
  - El raw sigue en `~/inout_data/bench/raw/seq_074`.
  - Siguiente paso: mirar la trayectoria en ese raw y la ruta entre NSE (13, 56) y DE (8, 55). Posibles
    soluciones:
    - más holgura con los obstáculos pequeños (pilares) en `plan_bench.py`;
    - o un punto de paso que obligue a pasar al sur del pilar;
    - luego `plan_bench.py --keep-valid` y repetir solo la 074.
- **Volumen y tiempos**:
  - unos 105 MB por minuto de secuencia (LiDAR a 10 Hz); el piloto ocupa unos 16 GB;
  - RTF ≈ 1 con 2 trabajos en paralelo;
  - el post-proceso tarda entre el 10 y el 15 % de la duración de la secuencia.
- **Resultados GNSS de las 14 primeras** (`summarize.py`, error horizontal):
  - exterior: mediana 0,80 m, p95 5,4 m;
  - covered: mediana 6,4 m;
  - interior: mediana 21 m (fix en el 65 % de las épocas);
  - dentro del 1σ informado, solo el 23 % en exterior.

## 5. Problemas encontrados y arreglos (todos subidos)

1. **Excavación (foso al NE del edificio 3, taludes de 20–79°):** la seq_065 se atascó ahí. El planificador ahora
   calcula el suelo y su pendiente con las mallas de colisión: terreno, excavación, hormigón, suelos del edificio 3
   y la caja `b3_floor_0`. Bloquea más de 8°. ON pasa a (30, 70) y OEN a (80, 70).
2. **Faltaban obstáculos:** la colisión del edificio escaneado no estaba en la rejilla. Ahora se leen todas las
   colisiones de los SDF del mundo, con alturas relativas al suelo local.
3. **El seguidor recortaba los giros en U** con el lookahead y giraba antes de tiempo junto a obstáculos:
   - las inversiones de la ruta (más de 100°) son ahora puntos de parada obligada, como las esperas;
   - el lookahead baja de 1,5 a 1,0 m.
4. **Calle norte:** NSW y NSE estaban a 0,75 m de la fachada y el robot se atascaba al girar. Pasan al eje de la
   calle (y = 56) y se exige una holgura de 0,8 m en los giros sobre sí mismo.
5. **Detección de atascos:** si el robot avanza menos de 0,3 m en 60 s, el seguidor registra `ROUTE STUCK` y
   termina, y el lanzador marca la secuencia como fallida.
6. **`--keep-valid`:** cada vez que cambia el mundo o el planificador, se conservan las rutas válidas y solo se
   recomponen las demás.
   - Las 14 de la excavación y luego las 19 de la calle norte (con solape entre ambas).
   - Las secuencias ya generadas no cambian.
7. **Post-proceso:** `/tf_static` se publica al arrancar y se perdía con el recorte inicial; ahora se conserva.
   `/clock` baja a 100 Hz. `ros2 bag reindex` solo funciona si el bag está en un directorio propio
   (`bag/bag_0.mcap`).

## 6. Detalles del post-proceso (`bench/postprocess.py`)

- El GT sale de `/ground_truth` (Odometry de base_footprint en el mundo de Gazebo).
  - Mundo = ENU en 40.283644, −3.821479, h 730.25 m.
  - Se descartan los primeros 5 s tras el spawn.
  - `gt_map.tum` usa la inversa de `map2world_xy` (gnss_sim `data/urjc/frames.yaml`).
- Las etiquetas salen de la rejilla del planificador: `roof` es el techo de la escena GNSS v2 y `covered` es la
  pasarela part30.
- GNSS: `ReceiverFilter` de gnss_sim con `config/urjc.yaml` a 1 Hz, sobre la antena verdadera.
  - Palanca de la antena: (−0.24, 0.095, 0.383).
  - `seed` y `session_seed` = seed de la secuencia % 100000.
  - UTC = `date` + `start_utc` de la ruta + t.
  - Topics: `/gps/fix`, `/gnss_sim/satellites`, `/gnss_sim/truth`; log time = stamp + 45 ms.
- Bag final: MCAP con zstd, escrito con la librería `mcap`. Los esquemas de los tipos nuevos salen de
  `rosbags` `generate_msgdef`.

## 7. Limitaciones conocidas (para el informe)

- **GNSS en interior:**
  - el receptor real sigue unos 14 satélites débiles; el simulado, unos 4;
  - las secuencias que empiezan dentro casi no tienen fix hasta salir (seq_001, seq_002);
  - he comprobado que el número de plantas no es la causa (informe de gnss_sim).
- **Covarianza:** la covarianza informada por el filtro es optimista.
- **Edificio:** el edificio de la escena GNSS (Catastro + IGN) no es exactamente el edificio escaneado de
  Gazebo.

## 8. Pendiente

1. Arreglar y repetir la seq_074. Confirmar que 055 y 093 terminaron bien y ejecutar `summarize.py` con las 20.
2. Pasar al usuario la tabla del piloto y esperar sus comentarios.
3. Después, generar las 80 restantes. Una lista con todas menos el piloto, o `--seqs`. Hacen falta unos 60 GB;
   ahora hay unos 44 GB libres, así que conviene liberar espacio antes.
4. Con nuevas grabaciones reales:
   - calibrar el modelo de señal débil en interior, `receiver.rtk` y `navigation_filter`;
   - añadir interferencia, antena y vegetación por fecha.

## 9. Avisos para quien siga

- **No usar `pkill -f` ni `kill` sobre `pgrep -f '<patrón>'`:** el patrón coincide con la propia shell y la mata
  (exit 144). Mata por PID o por grupo de procesos (`kill -INT -- -<pgid>`), sacando el PID de `ps`.
- **`rm -rf` con globs relativos lo bloquea la comprobación de seguridad:** usa rutas absolutas explícitas.
- **`ros2 bag record` en Rolling** necesita `--topics`.
- **Gazebo en paralelo:** `ROS_DOMAIN_ID` y `GZ_PARTITION` distintos por trabajo, y `GZ_IP=127.0.0.1` (lo hace
  `run_bench.py`).
