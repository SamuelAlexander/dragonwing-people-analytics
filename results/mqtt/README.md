# MQTT capture, 2026-12-15 (IQ-9075, qimsdk-people container, mosquitto 2.0.18 on the host)

`mosquitto_sub_scenes.log`: the queue, waiting-room and gate scenes with the scene files
of this repository (after the 10 Dec geometry review). Subscriber started first, on the board:

    timeout 60 mosquitto_sub -h 127.0.0.1 -t "people/#" -v > /tmp/pa_mqtt.log &
    EXTRA="--mqtt 127.0.0.1" ./scripts/run_scenes.sh queue waiting-room gate
    # then /tmp/pa_mqtt.log copied here as mosquitto_sub_scenes.log

2,348 messages: `people/<scene>/tracks` once per frame (697 + 959 + 494),
`people/<scene>/events` (31 queue, 80 waiting room, 2 gate), `people/<scene>/status` once per
second of video (28 + 40 + 17). The run's track logs and events.jsonl files came out
byte-identical to the committed `results/<scene>/`, so this log matches them. The waiting
room's one `dwell_over` (track 9, t 20.75 s, limit 20 s) and each scene's last status are the
how-it-works diagram's dashboard (images/src/how-it-works.html).

# MQTT check, 2026-12-09 (IQ-9075, QIM SDK 2.1 container, mosquitto 2.0.18 on the host)

Subscriber started first, then the gate and counter scenes with `--mqtt`:

    timeout 40 mosquitto_sub -h 127.0.0.1 -t "people/#" -v > results/mqtt/mosquitto_sub.log &
    EXTRA="--mqtt 127.0.0.1" ./scripts/run_scenes.sh gate counter

1,125 messages: `people/<scene>/tracks` once per frame (494 + 510, from qtimlmetaparser,
class labels kept), `people/<scene>/events` (2 gate crossings, 85 counter zone events),
`people/<scene>/status` once per second of video (17 each).
