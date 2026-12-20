# Prueba independiente desde Windows

## 1. Auditoría local en PowerShell

Con Git y Python 3.11 o posterior, usa una carpeta nueva. Este paso verifica los archivos publicados y recalcula las medianas. Para generar tiempos propios continúa en WSL2.

```powershell
git clone https://github.com/DannyBaanks/Fast20-Zig.git
cd Fast20-Zig
git rev-parse HEAD
py -3 bench/verify.py
```

La evidencia publicada debe dar `Geometric mean 3.110x`. Si aparece `SHA-256 mismatch`, comprueba que el checkout conserve los bytes originales. El repositorio desactiva la conversión automática a CRLF.

## 2. Ejecución en WSL2

El motor requiere Linux x86-64, memoria virtual POSIX y código ejecutable generado por el JIT. La ruta propuesta para Windows es una distribución Linux x86-64 en WSL2. No se ha probado esta guía en Windows. Los resultados de WSL2 corresponden al entorno virtualizado.

Desde PowerShell comprueba la versión de tu distribución con `wsl -l -v`. Entra a la distribución WSL2 con `wsl`. Dentro de Linux clona de nuevo en el sistema de archivos de Linux. Usa Zig 0.16.0, libc y las herramientas de compilación de C.

```bash
cd ~
git clone https://github.com/DannyBaanks/Fast20-Zig.git
cd Fast20-Zig
git rev-parse HEAD
uname -m
zig version
zig build test --summary all
zig build -Doptimize=ReleaseFast -Dcpu=native
printf A | ./zig-out/bin/fast20-zig examples/echo.mb
```

Verifica que la arquitectura sea `x86_64`. En el equipo original pasaron 12 tests y el último comando imprimió `A` sin salto de línea. Este ejemplo corto comprueba entrada y salida. La prueba de Lisp del paso siguiente exige actividad del JIT.

## 3. Medición independiente

Prepara Python 3.11+, Rust con Cargo, Clang, GNU time en `/usr/bin/time`, curl, tar, unzip, sha256sum, awk, Bash y acceso a GitHub. La referencia usó rustc 1.98.1 y Clang 21.0.0. Reserva al menos 6 GiB de RAM disponible dentro del invitado. Si hay varios agentes en un mismo equipo, ejecuta una sola serie a la vez. Usa un nombre nuevo por ejecución.

```bash
free -h
bash bench/reproduce.sh wsl-01
python3 bench/audit.py evidence/wsl-01
```

La comparación usa los dos motores compilados en el mismo invitado. El código 3 indica que no se cumplió una condición de memoria o rendimiento. Conserva también los intentos fallidos. Si el sistema bloquea memoria ejecutable o el acceso a `/proc`, anota el error y el entorno. Evita cambiar las protecciones para forzar un resultado.

## Qué devolver

Incluye el commit, CPU, versión de Windows y WSL, distribución, RAM asignada, versiones de los compiladores y estado de salida. Adjunta `evidence/wsl-01/protocol.log`, los JSON de conformidad y `series/runs.jsonl` cuando existan. Conserva el directorio completo para reproducir discrepancias. Revisa nombres de equipo y rutas personales antes de compartir registros. Reporta las tres medianas de cada VM aunque el resultado sea desfavorable.
