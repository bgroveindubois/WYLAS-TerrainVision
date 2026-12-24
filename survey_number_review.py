"""Review replacement point numbers before exporting or repairing survey figures."""

from collections import Counter
from heapq import nsmallest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QDialogButtonBox, QFormLayout, QHeaderView, QLabel, QSpinBox,
                               QTableWidget, QTableWidgetItem)

import dialogs
from survey_numbering import MAX_POINT_NUMBER
from survey_point_edits import audit_project_figure_numbers, plan_project_figure_numbers


_PREVIEW_LIMIT = 100


def review_figure_numbers(parent, project, *, for_export=True):
    plan, suggested = audit_project_figure_numbers(project)
    if not plan[2]:
        return plan
    box, root = dialogs.dialog(parent, "Review PNEZD point numbers" if for_export else "Review project point numbers", 790, 440)
    box.setObjectName("surveyFigureNumberReview")
    counts = Counter(shot.point_number for shot in project.draft_shots)
    duplicates = {number for number, count in counts.items() if count > 1}
    issue = ("The audit found duplicate point numbers. It also checks numeric order within each survey figure."
             if duplicates else "Some points are out of numeric order in their survey figures.")
    scope = ("After the CSV is written, the same repair updates the open project."
             if for_export else "Applying the repair updates the open project.")
    intro = QLabel(f"{issue} Choose the first replacement number and review the affected points. "
                   f"Later replacements skip numbers in use. {scope} Undo restores the prior numbers. "
                   "Save the project to keep the repair.", objectName="figureNumberReviewIntro")
    intro.setWordWrap(True)
    root.addWidget(intro)

    form = QFormLayout()
    start = QSpinBox(objectName="figureRepairStart")
    start.setRange(1, MAX_POINT_NUMBER)
    start.setKeyboardTracking(False)
    start.setValue(suggested)
    form.addRow("First replacement point number", start)
    root.addLayout(form)

    status = QLabel(objectName="figureNumberReviewStatus")
    status.setTextFormat(Qt.TextFormat.PlainText)
    status.setWordWrap(True)
    root.addWidget(status)
    table = QTableWidget(0, 5, objectName="figureNumberReviewTable")
    table.setHorizontalHeaderLabels(["Current number", "Proposed number", "Point codes", "Reason", "Point / location"])
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    root.addWidget(table)

    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    proceed = buttons.button(QDialogButtonBox.StandardButton.Ok)
    proceed.setText("Apply repair and export" if for_export else "Apply repair")
    root.addWidget(buttons)
    reviewed = None
    reviewed_start = None
    by_id = {shot.id: shot for shot in project.draft_shots}

    def add_row(shot, after, reason):
        row = table.rowCount()
        table.insertRow(row)
        codes = ", ".join(assignment.code for assignment in shot.feature_assignments)
        xy = "  ".join(f"{axis} {value:,.3f}" for axis, value in zip(("E", "N"), shot.xyz))
        identity = " · ".join(filter(None, (shot.source_point_name, xy)))
        for column, value in enumerate((str(shot.point_number), str(after), codes, reason, identity)):
            item = QTableWidgetItem(value)
            if identity:
                item.setToolTip(identity)
            table.setItem(row, column, item)

    def preview():
        nonlocal reviewed, reviewed_start
        reviewed_start = start.value()
        reviewed = None
        table.setRowCount(0)
        proceed.setEnabled(False)
        try:
            candidate = plan_project_figure_numbers(project, repair_start=reviewed_start)
        except ValueError as error:
            status.setText(str(error))
            return
        changes = candidate[2]
        rows = nsmallest(_PREVIEW_LIMIT, changes, key=lambda change: change.after)
        changed = {change.shot_id for change in changes}
        retained = {shot.point_number: shot for shot in project.draft_shots
                    if shot.point_number in duplicates and shot.id not in changed}
        for change in rows:
            if (keeper := retained.pop(change.before, None)) is not None:
                add_row(keeper, change.before, "Keeps this number")
            reason = "Duplicate number" if change.before in duplicates else "Figure order"
            add_row(by_id[change.shot_id], change.after, reason)
        count = len(changes)
        message = f"{count:,} {'point needs' if count == 1 else 'points need'} a replacement number."
        if count > _PREVIEW_LIMIT:
            message += f" Showing the first {_PREVIEW_LIMIT:,} replacements."
        status.setText(message)
        reviewed = candidate
        proceed.setEnabled(True)

    def accept():
        if not start.hasAcceptableInput():
            return
        start.interpretText()
        if reviewed_start != start.value():
            preview()
        if reviewed is not None:
            box.accept()

    start.valueChanged.connect(preview)
    buttons.accepted.connect(accept)
    buttons.rejected.connect(box.reject)
    preview()
    start.setFocus()
    start.selectAll()
    if box.exec() == QDialog.DialogCode.Accepted:
        return reviewed
    return None
