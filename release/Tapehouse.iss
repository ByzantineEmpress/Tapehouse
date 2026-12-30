#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef AppTag
  #define AppTag "v1"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\Tapehouse"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif
#ifndef OutputName
  #define OutputName "Tapehouse-v1-setup-win64"
#endif
#ifndef IconFile
  #define IconFile "..\build\Tapehouse.ico"
#endif
#ifndef LicenseFile
  #define LicenseFile "..\LICENSE"
#endif

[Setup]
AppId={{9F4C6D2B-4E1A-4A5E-8B27-7E3C12D0F101}
AppName=Tapehouse
AppVerName=Tapehouse {#AppTag}
AppVersion={#AppVersion}
AppPublisher=ByzantineEmpress
AppPublisherURL=https://github.com/ByzantineEmpress/Tapehouse
AppSupportURL=https://github.com/ByzantineEmpress/Tapehouse/issues
AppUpdatesURL=https://github.com/ByzantineEmpress/Tapehouse/releases
DefaultDirName={autopf}\Tapehouse
DefaultGroupName=Tapehouse
DisableProgramGroupPage=yes
AllowNoIcons=yes
LicenseFile={#LicenseFile}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\Tapehouse.exe
UninstallDisplayName=Tapehouse
OutputDir={#OutputDir}
OutputBaseFilename={#OutputName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=yes
VersionInfoVersion={#AppVersion}.0
VersionInfoProductName=Tapehouse
VersionInfoDescription=Tapehouse VHS Recorder Installer

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "portable.txt,PORTABLE.txt,Tapehouse.ini"

[Icons]
Name: "{autoprograms}\Tapehouse"; Filename: "{app}\Tapehouse.exe"; WorkingDir: "{app}"; IconFilename: "{app}\Tapehouse.exe"; AppUserModelID: "ByzantineEmpress.Tapehouse"; Comment: "Capture, restore, and archive VHS recordings"
Name: "{autodesktop}\Tapehouse"; Filename: "{app}\Tapehouse.exe"; WorkingDir: "{app}"; IconFilename: "{app}\Tapehouse.exe"; AppUserModelID: "ByzantineEmpress.Tapehouse"; Tasks: desktopicon; Comment: "Capture, restore, and archive VHS recordings"

[Run]
Filename: "{app}\Tapehouse.exe"; Description: "{cm:LaunchProgram,Tapehouse}"; Flags: nowait postinstall skipifsilent
