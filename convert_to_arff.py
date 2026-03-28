#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conversor de Excel (.xlsx) para ARFF
Dataset: Gallstone Status Prediction
"""

import pandas as pd
from datetime import datetime
import sys
import os

def clean_column_name(name):
    """
    Limpa nomes de colunas para formato ARFF válido
    """
    name = str(name).strip()
    name = name.replace(' ', '_')
    name = name.replace('(', '')
    name = name.replace(')', '')
    name = name.replace('/', '_')
    name = name.replace('%', '_percent')
    name = name.replace('-', '_')
    name = name.replace(',', '')
    return name

def convert_xlsx_to_arff(input_file, output_file):
    """
    Converte arquivo Excel para formato ARFF (Weka)
    """
    
    print("=" * 70)
    print("🔄 CONVERSOR XLSX → ARFF")
    print("=" * 70)
    
    # Verificar se arquivo existe
    if not os.path.exists(input_file):
        print(f"❌ Erro: Arquivo '{input_file}' não encontrado!")
        sys.exit(1)
    
    # Ler arquivo Excel
    print(f"📂 Lendo arquivo: {input_file}")
    try:
        df = pd.read_excel(input_file, engine='openpyxl')
    except Exception as e:
        print(f"❌ Erro ao ler Excel: {e}")
        print("💡 Tente salvar o arquivo novamente no Excel/LibreOffice")
        sys.exit(1)
    
    print(f"✅ Dataset carregado com sucesso!")
    print(f"   • Instâncias: {len(df)}")
    print(f"   • Atributos: {len(df.columns)}")
    
    # Limpar nomes das colunas
    df.columns = [clean_column_name(col) for col in df.columns]
    
    # Identificar coluna target
    target_col = None
    for col in df.columns:
        if 'Gallstone' in col or 'Status' in col:
            target_col = col
            break
    
    if target_col is None:
        print("⚠️  Coluna target não encontrada automaticamente")
        target_col = df.columns[0]  # Usa primeira coluna como fallback
    
    print(f"🎯 Coluna target identificada: {target_col}")
    
    # Criar conteúdo ARFF
    arff_lines = []
    
    # Cabeçalho com metadados
    arff_lines.append("% Dataset: Gallstone Status Prediction")
    arff_lines.append(f"% Source: {os.path.basename(input_file)}")
    arff_lines.append(f"% Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    arff_lines.append(f"% Instances: {len(df)}")
    arff_lines.append(f"% Attributes: {len(df.columns)}")
    arff_lines.append(f"% Target: {target_col}")
    arff_lines.append("")
    arff_lines.append("@RELATION gallstone_dataset")
    arff_lines.append("")
    
    # Definir atributos
    print("\n📋 Processando atributos...")
    for col in df.columns:
        col_data = df[col]
        
        # Coluna target sempre como nominal binária
        if col == target_col:
            arff_lines.append(f"@ATTRIBUTE {col} {{0, 1}}")
            continue
        
        # Detectar tipo de dado
        if pd.api.types.is_numeric_dtype(col_data):
            # Verificar se é inteiro ou real
            if col_data.dropna().apply(lambda x: float(x).is_integer()).all():
                unique_vals = sorted(col_data.dropna().unique())
                if len(unique_vals) <= 5:  # Nominal discreto
                    vals = ', '.join(map(str, unique_vals))
                    arff_lines.append(f"@ATTRIBUTE {col} {{{vals}}}")
                else:
                    arff_lines.append(f"@ATTRIBUTE {col} NUMERIC")
            else:
                arff_lines.append(f"@ATTRIBUTE {col} NUMERIC")
        else:
            # Dados categóricos
            unique_vals = sorted(col_data.dropna().unique())
            if len(unique_vals) <= 10:
                vals = ', '.join([f"'{v}'" if isinstance(v, str) else str(v) for v in unique_vals])
                arff_lines.append(f"@ATTRIBUTE {col} {{{vals}}}")
            else:
                arff_lines.append(f"@ATTRIBUTE {col} STRING")
    
    # Seção de dados
    arff_lines.append("")
    arff_lines.append("@DATA")
    
    print("📊 Processando dados...")
    for idx, row in df.iterrows():
        data_values = []
        for col in df.columns:
            val = row[col]
            if pd.isna(val) or val is None:
                data_values.append('?')
            else:
                # Formatar números
                if isinstance(val, float):
                    if val.is_integer():
                        data_values.append(str(int(val)))
                    else:
                        data_values.append(f"{val:.2f}")
                else:
                    data_values.append(str(val))
        
        arff_lines.append(', '.join(data_values))
    
    # Escrever arquivo ARFF
    print(f"\n💾 Salvando arquivo: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(arff_lines))
    
    # Estatísticas finais
    print("\n" + "=" * 70)
    print("✅ CONVERSÃO CONCLUÍDA COM SUCESSO!")
    print("=" * 70)
    print(f"📁 Arquivo de entrada:  {input_file}")
    print(f"📁 Arquivo de saída:    {output_file}")
    print(f"📊 Total de instâncias: {len(df)}")
    print(f"📊 Total de atributos:  {len(df.columns)}")
    print(f"🎯 Target (Y):          {target_col}")
    
    # Distribuição da classe
    print("\n📈 DISTRIBUIÇÃO DA CLASSE TARGET:")
    print("-" * 70)
    class_dist = df[target_col].value_counts().sort_index()
    for cls, count in class_dist.items():
        pct = (count / len(df)) * 100
        bar = '█' * int(pct / 2)
        print(f"   Classe {cls}: {count:4d} ({pct:5.2f}%) {bar}")
    
    # Valores missing
    print("\n⚠️  VALORES MISSING POR COLUNA:")
    print("-" * 70)
    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        for col, count in missing_cols.items():
            pct = (count / len(df)) * 100
            print(f"   {col}: {count} ({pct:.2f}%)")
    else:
        print("   Nenhum valor missing encontrado! ✅")
    
    print("\n" + "=" * 70)
    print("🚀 Pronto! Use o arquivo .arff no Weka ou outros ferramentas ML")
    print("=" * 70)
    
    return output_file


# ============================================
# EXECUÇÃO PRINCIPAL
# ============================================

if __name__ == "__main__":
    # Configurar arquivos
    INPUT_FILE = 'dataset-uci.xlsx'
    OUTPUT_FILE = 'gallstone_dataset.arff'
    
    # Permitir argumentos da linha de comando
    if len(sys.argv) >= 2:
        INPUT_FILE = sys.argv[1]
    if len(sys.argv) >= 3:
        OUTPUT_FILE = sys.argv[2]
    
    # Executar conversão
    convert_xlsx_to_arff(INPUT_FILE, OUTPUT_FILE)