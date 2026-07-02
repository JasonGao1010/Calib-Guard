param(
  [Parameter(Mandatory=$true)][string]$PptxPath,
  [Parameter(Mandatory=$true)][string]$OutPngPath,
  [int]$Width = 1920,
  [int]$Height = 1080
)

$ErrorActionPreference = "Stop"
$tempDir = Join-Path $env:TEMP ("cyberppt_export_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tempDir | Out-Null
$localPptx = Join-Path $tempDir "input.pptx"
$localPng = Join-Path $tempDir "slide.png"
Copy-Item -LiteralPath $PptxPath -Destination $localPptx -Force
$ppt = New-Object -ComObject PowerPoint.Application
$ppt.Visible = [Microsoft.Office.Core.MsoTriState]::msoTrue
$presentation = $null
try {
  $presentation = $ppt.Presentations.Open($localPptx, $false, $false, $false)
  $slide = $presentation.Slides.Item(1)
  $slide.Export($localPng, "PNG", $Width, $Height) | Out-Null
  Copy-Item -LiteralPath $localPng -Destination $OutPngPath -Force
}
finally {
  if ($presentation -ne $null) {
    $presentation.Close()
  }
  $ppt.Quit()
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
  Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
}
