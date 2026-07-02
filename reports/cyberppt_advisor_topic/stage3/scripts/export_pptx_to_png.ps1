param(
  [Parameter(Mandatory=$true)][string]$PptxPath,
  [Parameter(Mandatory=$true)][string]$OutPngPath,
  [int]$Width = 1920,
  [int]$Height = 1080
)

$ErrorActionPreference = "Stop"
$ppt = New-Object -ComObject PowerPoint.Application
$ppt.Visible = [Microsoft.Office.Core.MsoTriState]::msoTrue
$presentation = $null
try {
  $presentation = $ppt.Presentations.Open($PptxPath, $false, $false, $false)
  $slide = $presentation.Slides.Item(1)
  $slide.Export($OutPngPath, "PNG", $Width, $Height) | Out-Null
}
finally {
  if ($presentation -ne $null) {
    $presentation.Close()
  }
  $ppt.Quit()
  [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
}
