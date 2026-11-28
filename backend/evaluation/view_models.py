"""Build display tables from evaluation results."""

import pandas as pd


def for_display(rows):
    """Tabelle fuer die Anzeige aufbereiten.

    Antworten, die es im Datensatz nicht gibt, stehen in eckigen
    Klammern. Die sollen im Dashboard nicht auftauchen, deshalb wird
    die Zelle geleert. Die Zeile bleibt stehen und zaehlt weiter als
    falsch - nur der erfundene Name verschwindet.
    """
    cleaned = []
    for row in rows:
        row = dict(row)
        value = str(row.get("predicted", ""))
        if value.startswith("["):
            row["predicted"] = "–"
        cleaned.append(row)
    return pd.DataFrame(cleaned)


def confusion_matrix(results):
    """Count the tickets for every pair of true label and predicted label.

    Rows are the true labels, columns are the model's answers. The labels
    come first in sorted order. Answers that are not a label (for example
    "[FEHLER]" for a failed request) get a column of their own after them.
    """
    labels = sorted({row["expected"] for row in results})
    frame = pd.DataFrame(results)
    others = sorted(set(frame["predicted"]) - set(labels))
    counts = pd.crosstab(frame["expected"], frame["predicted"])
    return counts.reindex(index=labels, columns=labels + others, fill_value=0)


def align_matrices(first, second):
    """Beide Matrizen auf dieselbe Reihenfolge der Kategorien bringen.

    Zeilen und Spalten sind danach identisch, damit die Zellen
    nebeneinander wirklich dasselbe Feld meinen. Spalten wie [FEHLER]
    stehen hinten.
    """
    names = list(first.columns) + list(second.columns)
    labels = sorted({n for n in names if not n.startswith("[")})
    extra = sorted({n for n in names if n.startswith("[")})
    rows = sorted(set(first.index) | set(second.index))
    order = labels + extra
    return tuple(
        frame.reindex(index=rows, columns=order, fill_value=0)
        .fillna(0).astype(int)
        for frame in (first, second)
    )
