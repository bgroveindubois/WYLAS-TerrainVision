;;; APPLOAD in Civil 3D for Windows, open the source DWG/DWT, then enter WYLASKEYS.
;;; This command reads the active drawing and the selected Survey files. It does
;;; not insert points, change any drawing settings, or save the drawing.
;;; Civil 3D COM: PointDescriptionKeySets on AeccDocument and FigurePrefixDatabases
;;; on AeccSurveyDocument. Survey linework code sets are external .f2f_xdef files.
;;; https://help.autodesk.com/cloudhelp/2016/CHS/Civil3D-DevGuide/files/GUID-B4B8FE05-2F6A-4605-B752-2944C3A0C332.htm
;;; https://help.autodesk.com/cloudhelp/2025/ENU/Civil3D-DevGuide/files/GUID-22B1ADD9-96D1-401D-AFDD-725B05FAEBA5.htm
;;; https://help.autodesk.com/cloudhelp/2023/ENU/Civil3D-UserGuide/files/GUID-EBFD2067-E5BE-49F2-95BD-0622B0D53133.htm

(vl-load-com)

(defun wk:try (function arguments / result)
  (setq result (vl-catch-all-apply function arguments))
  (if (not (vl-catch-all-error-p result)) result)
)

(defun wk:get (object property / value)
  (if (eq (type object) 'VLA-OBJECT)
    (progn
      (setq value (wk:try 'vlax-get-property (list object property)))
      (if (eq (type value) 'VARIANT) (vlax-variant-value value) value)
    )
  )
)

(defun wk:call (object method arguments)
  (if (eq (type object) 'VLA-OBJECT)
    (wk:try 'vlax-invoke-method (cons object (cons method arguments)))
  )
)

(defun wk:release-pair (/ release first second)
  (setq release (vl-registry-read
                  (strcat "HKEY_LOCAL_MACHINE\\" (vlax-machine-product-key)) "Release"))
  (if (and release
           (setq first (vl-string-search "." release))
           (setq second (vl-string-search "." release (1+ first))))
    (substr release 1 second)
  )
)

(defun wk:civil-document (acad progid / version application document)
  (setq version (wk:release-pair))
  (if version (setq application (wk:call acad 'GetInterfaceObject (list (strcat progid "." version)))))
  (if (not application) (setq application (wk:call acad 'GetInterfaceObject (list progid))))
  (if (eq (type application) 'VLA-OBJECT)
    (progn
      ;; Avoid initialization on releases which already supply an active document.
      (setq document (wk:get application 'ActiveDocument))
      (if (not document)
        (progn
          (wk:call application 'Init (list acad))
          (setq document (wk:get application 'ActiveDocument))
        )
      )
      document
    )
  )
)

(defun wk:text (value)
  (cond
    ((null value) "")
    ((eq value :vlax-true) "1")
    ((eq value :vlax-false) "0")
    ((eq (type value) 'VLA-OBJECT) (wk:text (wk:get value 'Name)))
    ((eq (type value) 'STR) value)
    (T (vl-princ-to-string value))
  )
)

(defun wk:csv (value / string start at)
  (setq string (wk:text value)
        start 0)
  (while (setq at (vl-string-search "\"" string start))
    (setq string (vl-string-subst "\"\"" "\"" string at)
          start (+ at 2))
  )
  (strcat "\"" string "\"")
)

(defun wk:write-record (file values / result value)
  (setq result (wk:csv (car values)))
  (foreach value (cdr values)
    (setq result (strcat result "," (wk:csv value)))
  )
  (write-line result file)
)

(defun wk:record-keys (collection / result group key)
  (if (eq (type collection) 'VLA-OBJECT)
    (vlax-for group collection
      (vlax-for key group
        (if (wk:get key 'Name)
          (setq result
            (cons (append
                    (list "DESCRIPTION" (wk:get group 'Name) (wk:get key 'Name))
                    (mapcar '(lambda (property) (wk:get key property))
                      '(Layer PointStyle PointLabelStyle Format OverrideLayer
                        OverridePointStyle OverridePointLabelStyle ScaleParameter
                        FixedScaleFactor ScaleXY ScaleZ UseDrawingScale RotationParameter
                        FixedRotation ClockwiseRotation LabelRotationParameter FixedLabelRotation
                        OverrideScaleParameter OverrideFixedScaleFactor OverrideRotationParameter
                        OverrideFixedRotation OverrideLabelRotationParameter OverrideLabelFixedRotation)))
                  result))
        )
      )
    )
  )
  (reverse result)
)

(defun wk:record-figures (survey / settings active-name collection database prefix result)
  (setq settings (wk:call survey 'GetUserSettings nil)
        active-name (wk:get settings 'CurrentFigurePrefixDatabase)
        collection (wk:get survey 'FigurePrefixDatabases))
  (if (and active-name (setq database (wk:call collection 'FindItem (list active-name))))
    (vlax-for prefix database
      (if (wk:get prefix 'Name)
        (setq result
          (cons (list "FIGURE" active-name (wk:get prefix 'Name) (wk:get prefix 'Layer)
                      (wk:get prefix 'Style) (wk:get prefix 'Site)
                      (wk:get prefix 'IsBreakline) (wk:get prefix 'IsLotLine))
                result))
      )
    )
  )
  (reverse result)
)

(defun wk:write-layers (file / layer name data)
  (setq layer (tblnext "LAYER" T))
  (while layer
    (setq name (cdr (assoc 2 layer))
          data (entget (tblobjname "LAYER" name)))
    (wk:write-record file (cons "LAYER" (cons name
      (mapcar '(lambda (field) (cdr (assoc field data))) '(62 420 370 6 70 290)))))
    (setq layer (tblnext "LAYER"))
  )
)

(defun wk:base (path)
  (strcat (vl-filename-base path) (vl-filename-extension path))
)

(defun wk:read-xml (path / document result)
  ;; MSXML honors the native XML declaration even when Civil exported UTF-16.
  (if (and path (setq document (wk:try 'vlax-create-object '("Msxml2.DOMDocument.6.0"))))
    (progn
      (setq result (wk:try 'wk:read-xml-document (list document path)))
      (vlax-release-object document)
      result
    )
  )
)

(defun wk:read-xml-document (document path)
  (vlax-put-property document 'async :vlax-false)
  (vlax-put-property document 'preserveWhiteSpace :vlax-true)
  (vlax-put-property document 'resolveExternals :vlax-false)
  (vlax-put-property document 'validateOnParse :vlax-false)
  (vlax-invoke-method document 'setProperty "ProhibitDTD" :vlax-true)
  (if (eq (vlax-invoke-method document 'load path) :vlax-true)
    (vlax-get-property (vlax-get-property document 'documentElement) 'xml)
  )
)

(defun wk:open-text (path access / mode)
  (setq mode (wk:try 'getvar '("LISPSYS")))
  (if (and mode (> mode 0))
    (open path access "utf8")
    (open path access)
  )
)

(defun wk:read-table (path / file line lines result)
  (if (and path (setq file (wk:open-text path "r")))
    (progn
      (while (setq line (read-line file)) (setq lines (cons line lines)))
      (close file)
      (setq result "")
      (foreach line (reverse lines) (setq result (strcat result line "\n")))
      result
    )
  )
)

(defun wk:publish (source target / previous saved)
  (if (findfile target)
    (progn
      (setq previous (strcat target ".previous"))
      (if (vl-file-rename target previous)
        (if (setq saved (vl-file-rename source target))
          (vl-file-delete previous)
          (if (not (vl-file-rename previous target))
            (princ (strcat "\nPrevious export remains at " previous "."))
          )
        )
      )
      saved
    )
    (vl-file-rename source target)
  )
)

(defun c:WYLASKEYS (/ *error* target temp file acad document survey key-records figure-records
                     description-path figure-path linework-path description-text figure-text linework-text
                     figure-mode record notes)
  (defun *error* (message)
    (if file (close file))
    (if (and temp (findfile temp)) (vl-file-delete temp))
    (if (and message (not (wcmatch (strcase message) "*CANCEL*,*QUIT*,*EXIT*")))
      (princ (strcat "\nWYLASKEYS: " message))
    )
    (princ)
  )
  (if (setq target (getfiled "Save WYLAS drawing keymap"
                    (strcat (getvar "DWGPREFIX") (vl-filename-base (getvar "DWGNAME"))) "keymap" 1))
    (progn
      (setq acad (vlax-get-acad-object)
            document (wk:civil-document acad "AeccXUiLand.AeccApplication")
            survey (wk:civil-document acad "AeccXUiSurvey.AeccSurveyApplication")
            key-records (wk:try 'wk:record-keys (list (wk:get document 'PointDescriptionKeySets))))
      (if (not key-records)
        (progn
          (princ "\nNo drawing description keys were read. You can supply a DescKey Editor CSV or TSV.")
          (setq description-path (getfiled "Optional description key CSV or TSV" "" "csv" 4)
                description-text (wk:try 'wk:read-table (list description-path)))
          (if (not description-text)
            (setq notes (cons "The drawing API returned no description keys and no table was read." notes))
          )
        )
      )
      (initget "Active File Skip")
      (setq figure-mode (getkword "\nFigure prefixes [Active/File/Skip] <Active>: "))
      (if (or (null figure-mode) (equal figure-mode "Active"))
        (setq figure-records (wk:try 'wk:record-figures (list survey)))
      )
      (if (or (equal figure-mode "File") (and (not figure-records) (not (equal figure-mode "Skip"))))
        (progn
          (if (not (equal figure-mode "File")) (princ "\nThe active Survey prefix database returned no definitions."))
          (setq figure-path (getfiled "Optional Civil 3D figure prefix .fdb_xdef" "" "fdb_xdef" 0)
                figure-text (wk:read-xml figure-path))
          (if (and figure-path (not figure-text))
            (setq notes (cons "The selected figure prefix XML could not be read." notes))
          )
        )
      )
      (princ "\nChoose the linework set used for Process Linework, or cancel to omit it.")
      (setq linework-path (getfiled "Optional Civil 3D linework code set .f2f_xdef" "" "f2f_xdef" 0)
            linework-text (wk:read-xml linework-path))
      (if (and linework-path (not linework-text))
        (setq notes (cons "The selected linework code-set XML could not be read." notes))
      )
      (setq temp (vl-filename-mktemp "wylas-keymap-" (vl-filename-directory target) ".tmp"))
      (if (setq file (wk:open-text temp "w"))
        (progn
          (wk:write-record file '("WYLAS-KEYMAP" "1"))
          (wk:write-record file (list "DRAWING" (getvar "DWGNAME") (getvar "ACADVER")))
          (foreach record key-records (wk:write-record file record))
          (foreach record figure-records (wk:write-record file record))
          (wk:write-layers file)
          (if description-text (wk:write-record file (list "ATTACHMENT" "description_table" (wk:base description-path) description-text)))
          (if figure-text (wk:write-record file (list "ATTACHMENT" "figure_prefixes" (wk:base figure-path) figure-text)))
          (if linework-text (wk:write-record file (list "ATTACHMENT" "linework_controls" (wk:base linework-path) linework-text)))
          (foreach record notes (wk:write-record file (list "DIAGNOSTIC" record)))
          (wk:write-record file '("END"))
          (close file)
          (setq file nil)
          (if (wk:publish temp target)
            (progn
              (princ (strcat "\nWYLASKEYS exported " (itoa (length key-records)) " drawing keys and "
                             (itoa (length figure-records)) " active figure definitions to " target "."))
              (if (not linework-text) (princ "\nNo linework code set was included."))
            )
            (*error* "The selected output could not be written.")
          )
        )
        (*error* "Could not open a temporary export beside the selected file.")
      )
    )
  )
  (princ)
)

(princ "\nWYLASKEYS loaded. Enter WYLASKEYS to export this Civil 3D drawing's survey keys.")
(princ)
