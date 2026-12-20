```bash
python3 -B bench/audit.py evidence/confirm91 strict
```

**Regla de oro.** Desde `workspace/assembly/malbolge/fast20_zig`, usa una sola serie completa. Conserva los intentos interrumpidos por separado. Los 6 GiB se comprueban antes de iniciar la serie.

## Verificar el resultado guardado

El comando de arriba lee las salidas y recalcula el resultado sin ejecutar las VM. Esta fue la salida local.

```text
Conformance: 10/10 each (C, Zig, Rust)
Differential: 2313
Phase/value: 13254
Lisp arithmetic: 8/8 (JIT, --no-jit, Rust, C)
startup: median peak RSS Rust 3204.3 MiB Zig 1797.7 MiB
startup: Rust 4.6593s Zig 2.4284s ratio 1.919x
fib4: median peak RSS Rust 3204.2 MiB Zig 1797.6 MiB
fib4: Rust 20.4801s Zig 5.4692s ratio 3.745x
fib1: median peak RSS Rust 3204.5 MiB Zig 1797.7 MiB
fib1: Rust 36.3585s Zig 8.6851s ratio 4.186x
Geometric mean 3.110x, speed gate True, first run >=6 GiB True
Measured gates satisfied. Check host and toolchain against PREREG.
```

## Repetir con nuevas mediciones

```bash
bash bench/reproduce.sh nueva-serie
```

**NO PROBADO de principio a fin como comando único.** Se probaron las etapas por separado. El script automatiza la descarga de las revisiones fijadas y usa directorios nuevos bajo `.zig-cache` y `evidence`. El nombre debe ser nuevo. Requiere Linux x86-64, Zig 0.16.0, Rust 1.98.1, Clang 21, Python 3, GNU time, curl, tar, unzip y acceso a GitHub. El [protocolo original](PREREG.md) identifica el equipo. Reserva varios minutos y evita correr otros benchmarks simultáneamente.

| Resultado | Interpretación |
| --- | --- |
| 0 en la auditoría | Se cumplieron los controles medidos. Compara el equipo y los compiladores con PREREG. |
| 3 | Falló el umbral de velocidad o de RAM. Conserva los registros y revisa la condición. |
| Excepción | Revisa el identificador del caso y sus archivos de salida antes de interpretar tiempos. |

## Trampas

- Usa el programa formado por init_module.mb y core.mb. Extraer el ZIP completo a stdout también incluye la licencia y cambia el hash.
- Verifica que estén los diez programas de conformidad Fast20. La copia local de referencia carecía de ellos.
- El límite de pasos desactiva el JIT en Zig. El fuzzer acotado prueba el intérprete. El ensayo Lisp usa tiempo límite externo y exige actividad del JIT.
- En la evidencia original, `series` es el intento interrumpido y `strict` es la serie completa. El script nuevo usa `series` dentro de su propio directorio.
- El [informe](evidence/confirm91/REPORT.md) cubre Fast20 de 19 trits. MalbolGrep usa Malbolge clásico de diez trits y necesita su propia medición.
