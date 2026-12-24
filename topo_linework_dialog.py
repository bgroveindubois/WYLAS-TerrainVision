"""Edit the project tokens used for survey linework controls."""

from dataclasses import replace

from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QTabWidget, QWidget

from dialogs import dialog
from topo_codes_dialog import _CONTROL_NAMES
from topo_standards import CONTROL_ARGUMENTS, CONTROL_KEYS, EXTRA_CONTROL_KEYS, DraftStandards


def edit_linework_mappings(parent, standards: DraftStandards) -> DraftStandards | None:
    """Return updated drafting standards after Apply, or None after Cancel."""
    box, layout = dialog(parent, "Linework code mappings", 455, 475)
    box.setObjectName("topoLineworkMappings")
    tabs = QTabWidget()
    layout.addWidget(tabs)
    fields = {}

    for title, keys, optional in (("Lines and arcs", CONTROL_KEYS, False), ("Extended controls", EXTRA_CONTROL_KEYS, True)):
        page = QWidget()
        form = QFormLayout(page)
        tabs.addTab(page, title)
        if optional:
            form.addRow(QLabel("Leave a token blank to disable its control."))
        for key in keys:
            editor = QLineEdit(standards.controls.get(key, ""), objectName=f"topoLineworkControl_{key}")
            if optional:
                editor.setPlaceholderText("Disabled")
            if key in CONTROL_ARGUMENTS:
                editor.setToolTip(CONTROL_ARGUMENTS[key])
            form.addRow(_CONTROL_NAMES[key], editor)
            fields[key] = editor
        if not optional:
            auto_begin = QCheckBox("Add Begin to the first shot of a figure", objectName="topoLineworkAutoBegin")
            auto_begin.setChecked(standards.auto_begin)
            form.addRow(auto_begin)

    error = QLabel(objectName="topoLineworkError")
    error.setWordWrap(True)
    layout.addWidget(error)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Cancel,
                               objectName="topoLineworkActions")
    layout.addWidget(buttons)
    result = None

    def apply():
        nonlocal result
        try:
            controls = {key: editor.text().strip() for key, editor in fields.items()}
            updated = replace(standards, controls=controls, auto_begin=auto_begin.isChecked())
            for key, token in updated.controls.items():
                if not token or token == standards.controls.get(key):
                    continue
                if token in standards.codes or token in standards.palette:
                    raise ValueError(f"{token} is already a feature code. Choose a different token for {_CONTROL_NAMES[key]}.")
                if token != key and token in fields:
                    raise ValueError(f"{token} is reserved for the {_CONTROL_NAMES[token]} control.")
                if updated.delimiter in token or (updated.comment_escape and updated.comment_escape in token):
                    raise ValueError(f"{_CONTROL_NAMES[key]} cannot contain the field separator or comment marker.")
        except ValueError as issue:
            error.setText(str(issue))
            return
        result = updated
        box.accept()

    apply_button = buttons.button(QDialogButtonBox.StandardButton.Apply)
    apply_button.setDefault(True)
    apply_button.clicked.connect(apply)
    buttons.rejected.connect(box.reject)
    return result if box.exec() == QDialog.DialogCode.Accepted else None
