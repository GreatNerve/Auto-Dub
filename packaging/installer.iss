; Inno Setup recipe: puts the packaged application into one setup file.
; Run it through packaging/build.py, which passes the version.

[Setup]
AppId={{6E0B1C53-5F1B-4B0E-9C39-7C1D3B0C2A51}
AppName=Auto-Dub
AppVersion={#Version}
AppPublisher=GreatNerve
DefaultDirName={autopf}\Auto-Dub
DefaultGroupName=Auto-Dub
DisableProgramGroupPage=yes
; Installs for the current user only, so no administrator password is needed.
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.22000
OutputDir=..\dist
OutputBaseFilename=AutoDub-Setup
SetupIconFile=..\build\app_icon.ico
UninstallDisplayIcon={app}\AutoDub.exe
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"

[Files]
Source: "..\dist\AutoDub\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{group}\Auto-Dub"; Filename: "{app}\AutoDub.exe"
Name: "{autodesktop}\Auto-Dub"; Filename: "{app}\AutoDub.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AutoDub.exe"; Description: "Start Auto-Dub"; Flags: nowait postinstall skipifsilent
