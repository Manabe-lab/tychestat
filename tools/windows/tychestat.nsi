; TycheStat installer for Windows (built by build_windows.sh with makensis).
; Installs for the current user only: no administrator rights are needed.
; Defines passed by the build script: VERSION, STAGE (the prepared folder), OUTFILE.

Unicode true
SetCompressor /SOLID lzma
RequestExecutionLevel user

!include "MUI2.nsh"

Name "TycheStat ${VERSION}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\TycheStat"
InstallDirRegKey HKCU "Software\TycheStat" "InstallDir"
BrandingText "TycheStat ${VERSION}"

VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=1033 "ProductName" "TycheStat"
VIAddVersionKey /LANG=1033 "FileDescription" "TycheStat installer"
VIAddVersionKey /LANG=1033 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "LegalCopyright" "TycheStat"

!define MUI_ICON "${STAGE}\tychestat.ico"
!define MUI_UNICON "${STAGE}\tychestat.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\TycheStat.bat"
!define MUI_FINISHPAGE_RUN_TEXT "$(RunNow)"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Japanese"
!insertmacro MUI_LANGUAGE "English"

LangString RunNow ${LANG_JAPANESE} "TycheStat を起動する"
LangString RunNow ${LANG_ENGLISH} "Start TycheStat"
LangString DesktopIcon ${LANG_JAPANESE} "TycheStat"
LangString DesktopIcon ${LANG_ENGLISH} "TycheStat"

Function .onInit
  !insertmacro MUI_LANGDLL_DISPLAY
FunctionEnd

Section "TycheStat" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  ; replace an older version cleanly (only the folders this installer owns)
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  File /r "${STAGE}\*.*"

  WriteRegStr HKCU "Software\TycheStat" "InstallDir" "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\TycheStat"
  CreateShortcut "$SMPROGRAMS\TycheStat\TycheStat.lnk" "$INSTDIR\TycheStat.bat" "" "$INSTDIR\tychestat.ico" 0 SW_SHOWMINIMIZED
  CreateShortcut "$SMPROGRAMS\TycheStat\Uninstall TycheStat.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\TycheStat.lnk" "$INSTDIR\TycheStat.bat" "" "$INSTDIR\tychestat.ico" 0 SW_SHOWMINIMIZED

  !define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\TycheStat"
  WriteRegStr HKCU "${UNINST}" "DisplayName" "TycheStat"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "Publisher" "TycheStat"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\tychestat.ico"
  WriteRegStr HKCU "${UNINST}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  ; remove only what the installer put there (never the whole folder recursively)
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\app"
  RMDir /r "$INSTDIR\docs"
  RMDir /r "$INSTDIR\tools"
  Delete "$INSTDIR\TycheStat.bat"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\README.ja.md"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\tychestat.ico"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$DESKTOP\TycheStat.lnk"
  Delete "$SMPROGRAMS\TycheStat\TycheStat.lnk"
  Delete "$SMPROGRAMS\TycheStat\Uninstall TycheStat.lnk"
  RMDir "$SMPROGRAMS\TycheStat"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\TycheStat"
  DeleteRegKey HKCU "Software\TycheStat"
SectionEnd
