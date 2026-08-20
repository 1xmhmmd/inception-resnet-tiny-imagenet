param([Parameter(Mandatory=$true)][string]$DataDir)
python -m src.train --data-dir $DataDir
