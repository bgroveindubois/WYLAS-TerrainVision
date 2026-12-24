"""Show source datasets in their processing order in Project Explorer."""

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem, QTreeWidgetItemIterator

from source_lineage import source_dependencies


_DATA_ROLE = Qt.ItemDataRole.UserRole


class SourcesTree(QTreeWidget):
    def __init__(self):
        super().__init__(objectName="sourceLineage")
        self.setHeaderHidden(True)
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.setIndentation(14)
        self.setExpandsOnDoubleClick(False)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

    def items(self):
        iterator = QTreeWidgetItemIterator(self)
        while (item := iterator.value()) is not None:
            yield item
            iterator += 1

    def find_dataset_item(self, dataset_id):
        return next((item for item in self.items() if item.data(0, _DATA_ROLE) == dataset_id), None)

    def rebuild(self, project, preferred_id=None):
        old = self.currentItem()
        focus = preferred_id or (old.data(0, _DATA_ROLE) if old is not None else None)
        selected = {item.data(0, _DATA_ROLE) for item in self.selectedItems()} if preferred_id is None else set()
        expanded = {item.data(0, _DATA_ROLE): item.isExpanded() for item in self.items() if item.childCount()}
        datasets = {dataset.id: dataset for dataset in project.datasets}
        dependencies = source_dependencies(project)
        primary = project.primary
        rows, parents = {}, {}

        for dataset_id, dataset in datasets.items():
            inputs = dependencies.get(dataset_id, ())
            if inputs:
                parents[dataset_id] = inputs[0]
            suffix = "Missing" if dataset.missing else "Primary" if primary is dataset else dataset.kind
            label = " · ".join(part for part in (dataset.name, dataset.group, suffix) if part)
            item = rows[dataset_id] = QTreeWidgetItem((label,))
            item.setData(0, _DATA_ROLE, dataset_id)
            details = str(dataset.path)
            if inputs:
                details += "\n\nInput sources\n" + "\n".join(datasets[input_id].name for input_id in inputs)
            item.setToolTip(0, details)
            item.setCheckState(0, Qt.CheckState.Checked if dataset.visible else Qt.CheckState.Unchecked)

        # Stale or hand-edited lineage in a saved project cannot make a tree cycle.
        for dataset_id in parents.copy():
            seen = {dataset_id}
            ancestor = parents.get(dataset_id)
            while ancestor is not None:
                if ancestor in seen:
                    del parents[dataset_id]
                    break
                seen.add(ancestor)
                ancestor = parents.get(ancestor)

        with QSignalBlocker(self):
            self.clear()
            self.addTopLevelItems([item for dataset_id, item in rows.items() if dataset_id not in parents])
            for dataset_id, parent_id in parents.items():
                rows[parent_id].addChild(rows[dataset_id])
            for dataset_id, item in rows.items():
                if dataset_id in selected:
                    item.setSelected(True)

            target = rows.get(focus) or self.topLevelItem(0)
            if target is not None:
                if selected.intersection(rows):
                    self.setCurrentItem(target, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
                else:
                    self.setCurrentItem(target)
            for dataset_id, item in rows.items():
                if item.childCount():
                    item.setExpanded(expanded.get(dataset_id, True))
            if preferred_id in rows:
                self.scrollToItem(target)
