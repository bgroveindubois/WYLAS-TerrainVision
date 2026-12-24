"""Collect the observed site conditions used to estimate gradebreak settings."""

from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QVBoxLayout, QWizard, QWizardPage

from setting_widgets import SettingFields
from terrain_estimate import SiteAnswers
from tool_settings import FieldDefinition


ROAD_WIDTH = FieldDefinition("road_width_m", "Typical road width", "", SiteAnswers.road_width_m, .30, 100., "horizontal", digits=2)
FUZZ = FieldDefinition("fuzz_m", "Expected elevation noise", "", SiteAnswers.fuzz_m, 0, 20., "vertical", digits=3)


class TerrainQuestions(QWizard):
    def __init__(self, parent, *, horizontal, vertical, answers, offer_analysis, inspect_source=False):
        super().__init__(parent)
        self.setObjectName("gradebreakTerrainQuestions")
        self.setWindowTitle("Estimate gradebreak settings")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage)
        self.setButtonText(QWizard.WizardButton.FinishButton, "Estimate")
        self.resize(540, 390)

        roads = self._page("Roads and paved features", "Describe the roads and pavement edges within the area to be processed.")
        self.roads = QCheckBox("Roads are present", objectName="estimateRoads")
        self.roads.setChecked(answers.road_surface != "none")
        roads.addWidget(self.roads)
        form = QFormLayout()
        self.surface = QComboBox(objectName="estimateRoadSurface")
        self.surface.addItem("Unpaved", "unpaved")
        self.surface.addItem("Paved", "paved")
        self.surface.setCurrentIndex(max(0, self.surface.findData(answers.road_surface)))
        form.addRow("Typical road surface", self.surface)
        roads.addLayout(form)
        self.width = SettingFields((ROAD_WIDTH,), {ROAD_WIDTH.key: answers.road_width_m}, horizontal, vertical)
        roads.addWidget(self.width)
        self.ditches = QCheckBox("Roads have side ditches", objectName="estimateSideDitches")
        self.ditches.setChecked(answers.side_ditches)
        roads.addWidget(self.ditches)
        self.curbs = QCheckBox("Curb and gutter are present", objectName="estimateCurbs")
        self.curbs.setChecked(answers.curbs)
        roads.addWidget(self.curbs)
        roads.addStretch()
        for control in (self.surface, self.width, self.ditches):
            control.setEnabled(self.roads.isChecked())
            self.roads.toggled.connect(control.setEnabled)

        cover = self._page("Ground cover and buildings", "Describe what can obstruct the LiDAR view of the ground.")
        self.trees = QCheckBox("Trees are present", objectName="estimateTrees")
        self.trees.setChecked(answers.trees)
        self.canopy = QCheckBox("Some areas have more than 30% tree cover", objectName="estimateTreeCover")
        self.canopy.setChecked(answers.tree_cover_over_30)
        self.canopy.setEnabled(self.trees.isChecked())
        self.trees.toggled.connect(self.canopy.setEnabled)
        self.vegetation = QCheckBox("Other vegetation is present", objectName="estimateVegetation")
        self.vegetation.setChecked(answers.vegetation)
        self.buildings = QCheckBox("Buildings are present", objectName="estimateBuildings")
        self.buildings.setChecked(answers.buildings)
        for control in (self.trees, self.canopy, self.vegetation, self.buildings):
            cover.addWidget(control)
        cover.addStretch()

        grading = self._page("Cut and fill slopes and survey noise",
                             "Choose the slopes you expect to see and enter the typical vertical variation on an even surface.")
        self.fuzz = SettingFields((FUZZ,), {FUZZ.key: answers.fuzz_m}, horizontal, vertical)
        grading.addWidget(self.fuzz)
        self.slopes = {}
        for ratio in (1, 2, 3):
            control = QCheckBox(f"{ratio}:1 cut or fill (horizontal to vertical)", objectName=f"estimateSlope{ratio}")
            control.setChecked(ratio in answers.cut_fill_ratios)
            self.slopes[ratio] = control
            grading.addWidget(control)
        self.inspect_source = QCheckBox("Inspect the survey source at coarse resolution", objectName="estimateInspectSource")
        self.inspect_source.setToolTip("Check recorded LAS classes and available source spacing to refine the estimate.")
        self.inspect_source.setVisible(offer_analysis)
        self.inspect_source.setChecked(offer_analysis and inspect_source)
        grading.addWidget(self.inspect_source)
        grading.addStretch()

    def _page(self, title, subtitle):
        page = QWizardPage()
        page.setTitle(title)
        page.setSubTitle(subtitle)
        self.addPage(page)
        return QVBoxLayout(page)

    def answers(self):
        roads = self.roads.isChecked()
        trees = self.trees.isChecked()
        return SiteAnswers(road_surface=self.surface.currentData() if roads else "none",
                           side_ditches=roads and self.ditches.isChecked(), road_width_m=self.width.values()[ROAD_WIDTH.key],
                           trees=trees, tree_cover_over_30=trees and self.canopy.isChecked(), fuzz_m=self.fuzz.values()[FUZZ.key],
                           buildings=self.buildings.isChecked(), curbs=self.curbs.isChecked(),
                           cut_fill_ratios=tuple(ratio for ratio, control in self.slopes.items() if control.isChecked()),
                           vegetation=self.vegetation.isChecked())
