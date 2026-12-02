### Funciones para bloque de Modelos clásicos
##############################################

# Paquetes
import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

# Funciones de selección forward y backward para modelos lineales de statsmodels
# Reutilizada de https://cienciadedatos.net/documentos/py10b-regresion-lineal-multiple-python,
# web mantenida por Joaquín Amat [CC BY-NC-SA]
# ==============================================================================

def forward_selection(
    X: pd.DataFrame,
    y: pd.Series,
    criterio: str='aic',
    add_constant: bool=True,
    verbose: bool=True
)-> list:
    """
    Realiza un procedimiento de selección de variables hacia adelante (forward)
    utilizando como criterio de bondad la métrica especificada. El procedimiento
    se detiene cuando no es posible mejorar más el modelo añadiendo variables.

    Parameters
    ----------
    X: pd.DataFrame
        Matriz de predictores
    y: pd.Series
        Variable respuesta
    metrica: str, default='aic'
        Métrica utilizada para seleccionar las variables. Debe ser una de las
        siguientes opciones: 'aic', 'bic', 'rsquared_adj'.
    add_constant: bool, default=True
        Si `True` añade una columna de 1s a la matriz de predictores con el
        con el nombre de intercept.
    verbose: bool, default=True
        Si `True` muestra por pantalla los resultados de cada iteración.

    Returns
    -------
    seleccion: list
        Lista con las variables seleccionadas.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    if add_constant:
        X = sm.add_constant(X, prepend=True).rename(columns={'const':'intercept'})

    restantes = X.columns.to_list()
    seleccion = []
    if criterio == 'rsquared_adj':
        mejor_metrica = -np.inf
        ultima_metrica = -np.inf
    else:
        mejor_metrica = np.inf
        ultima_metrica = np.inf

    while restantes:
        metricas = []
        for candidata in restantes:
            seleccion_temp = seleccion + [candidata]
            modelo  = sm.OLS(endog=y, exog=X[seleccion_temp])
            modelo_res = modelo.fit()
            metrica = getattr(modelo_res, criterio)
            metricas.append(metrica)
        if criterio == 'rsquared_adj':
            mejor_metrica = max(metricas)
            if mejor_metrica > ultima_metrica:
                mejor_variable = restantes[np.argmax(metricas)]
            else:
                break
        else:
            mejor_metrica = min(metricas)
            if mejor_metrica < ultima_metrica:
                mejor_variable = restantes[np.argmin(metricas)]
            else:
                break

        seleccion.append(mejor_variable)
        restantes.remove(mejor_variable)
        ultima_metrica = mejor_metrica

        if verbose:
            print(f'variables: {seleccion} | {criterio}: {mejor_metrica:.3f}')

    return sorted(seleccion)


def backward_selection(
    X: pd.DataFrame,
    y: pd.Series,
    criterio: str='aic',
    add_constant: bool=True,
    verbose: bool=True
)-> list:
    """
    Realiza un procedimiento de selección de variables hacia atrás (backward)
    utilizando como criterio de bondad la métrica especificada. El procedimiento
    se detiene cuando no es posible mejorar más el modelo eliminando variables.

    Parameters
    ----------
    X: pd.DataFrame
        Matriz de predictores
    y: pd.Series
        Variable respuesta
    metrica: str, default='aic'
        Métrica utilizada para seleccionar las variables. Debe ser una de las
        siguientes opciones: 'aic', 'bic', 'rsquared_adj'.
    add_constant: bool, default=True
        Si `True` añade una columna de 1s a la matriz de predictores con el
        con el nombre de intercept.
    verbose: bool, default=True
        Si `True` muestra por pantalla los resultados de cada iteración.

    Returns
    -------
    seleccion: list
        Lista con las variables seleccionadas.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    if add_constant:
        X = sm.add_constant(X, prepend=True).rename(columns={'const':'intercept'})

    # Se inicia con todas las variables como predictores
    seleccion = X.columns.to_list()
    modelo  = sm.OLS(endog=y, exog=X[seleccion])
    modelo_res = modelo.fit()
    ultima_metrica = getattr(modelo_res, criterio)
    mejor_metrica = ultima_metrica
    if verbose:
            print(f'variables: {seleccion} | {criterio}: {mejor_metrica:.3f}')

    while seleccion:
        metricas = []
        for candidata in seleccion:
            seleccion_temp = seleccion.copy()
            seleccion_temp.remove(candidata)
            modelo  = sm.OLS(endog=y, exog=X[seleccion_temp])
            modelo_res = modelo.fit()
            metrica = getattr(modelo_res, criterio)
            metricas.append(metrica)
        if criterio == 'rsquared_adj':
            mejor_metrica = max(metricas)
            if mejor_metrica > ultima_metrica:
                peor_variable = seleccion[np.argmax(metricas)]
            else:
                break
        else:
            mejor_metrica = min(metricas)
            if mejor_metrica < ultima_metrica:
                peor_variable = seleccion[np.argmin(metricas)]
            else:
                break

        seleccion.remove(peor_variable)
        ultima_metrica = mejor_metrica

        if verbose:
            print(f'variables: {seleccion} | {criterio}: {mejor_metrica:.3f}')

    return sorted(seleccion)



# Función para comparar y seleccionar el mejor modelo de los proporcionados
# en 'mod', con la métrica AIC o BIC
def anova_selection(mod, metrica, datos):
    """
    Evalúa la métrica considerada para un conjunto de modelos.

    Parameters
    ----------
    mod: lista
    metrica: str
        Métrica utilizada para seleccionar el modelo. Debe ser una de las
        siguientes opciones: 'aic', 'bic'.
    datos: pdDataFrame
        Conjunto de datos sobre los que evaluar los modelos

    Returns
    -------
    modelo: list
        modelo con el mejor valor de la métrica.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    valores = []
    for i in range(len(mod)):
        ajuste = smf.ols(mod[i], data = datos).fit()
        valores.append(round(getattr(ajuste, metrica),4))
        pos = valores.index(min(valores))
    return mod[pos]

# Funciones para el análisis de influencia

# Función para el análisis de influencia mediante la distancia de Cook
# ==============================================================================

def influence_cooks(data: pd.DataFrame,infl_val: pd.Series)-> list:
    """
    Realiza el análisis de influencia mediante la distancia de Cook. Representa gráficamente
    el análisis de influencia y si hay alguna observación influyente nos proporciona la
    información de entrada.

    Parameters
    ----------
    data: pd.DataFrame
        Objeto con los datos del modelo
    infl_val: pd.Series
        Objeto que contiene los valores de influencia de un modelo

    Returns
    -------
    seleccion: list
        Lista con observaciones influyentes según la distancia de Cook.
    """

    # Valores de distancia para cada observación
    cooks_dist = infl_val.cooks_distance[0]
    mean_cooks_list = [1 for i in data.index]
    # Gráfico de influencia
    plt.figure(figsize = (10, 4))
    plt.scatter(data.index, cooks_dist)
    plt.plot(data.index, mean_cooks_list, color="red")
    plt.xlabel('Observación')
    plt.ylabel('Distancia Cook')
    plt.title('Puntos influyentes')
    plt.show()
    # Puntos influyentes
    influencial_points = data.index[cooks_dist > 1]
    data.iloc[influencial_points, :]

    return sorted(influencial_points)


def influence_dfbetas(modelo, infl_val):
    """
    Realiza el análisis de influencia mediante el estadístico DFBETAS. Representa gráficamente
    el análisis de influencia y si hay alguna observación influyente nos porporciona la
    información de entrada.

    Parameters
    ----------
    modelo: modelo de statsmodels
        Objeto con el modelo ajustado
    infl_val: pd.Series
        Objeto que contiene los valores de influencia de un modelo

    Returns
    -------
    influencial_points:
        índice de los puntos influyentes apra cada coeficiente.
    """

    # Valores de distancia para cada observación
    dfbetas = infl_val.dfbetas
    coef = modelo.model.exog_names
    ncoef = len(coef)
    nsample = modelo.nobs
    data = pd.DataFrame(modelo.model.exog, columns = coef)

    # valor de influencia
    dfbetas_list = [2/np.sqrt(nsample) for i in data.index]
    # Diccionario de resultados
    influencial_points = dict()
    # Puntos influyentes
    for i in range(0, ncoef):
      influencial_points['dfbeta_'+coef[i]] = data.index[dfbetas[:,i] > dfbetas_list]

    return influencial_points

def influence_dffits(modelo, infl_val):
    """
    Realiza el análisis de influencia mediante el estadístico DFFITS. Representa gráficamente
    el análisis de influencia y si hay alguna observación influyente nos porporciona la
    información de entrada.

    Parameters
    ----------
    modelo: modelo de statsmodels
        Objeto con el modelo ajustado
    infl_val: pd.Series
        Objeto que contiene los valores de influencia de un modelo

    Returns
    -------
    influencial_points:
        índice de los puntos influyentes apra cada coeficiente.
    """

    # Valores de distancia para cada observación
    dffits = infl_val.dffits[0]
    coef = modelo.model.exog_names
    ncoef = len(coef)
    nsample = modelo.nobs
    data = pd.DataFrame(modelo.model.exog, columns = coef)

    # valor de influencia
    dffits_list = [2/np.sqrt(ncoef/nsample) for i in data.index]
    # Puntos influyentes
    influencial_points = data.index[dffits > dffits_list]

    return influencial_points

def influence_covratio(modelo,infl_val):
  # Extraer el leverage (h_ii)
  leverage = infl_val.hat_matrix_diag

  # Extraer residuos estudentizados (externally studentized residuals)
  studentized_residuals = infl_val.resid_studentized_external

  # Calcular COVRATIO
  n = modelo.nobs  # Número de observaciones
  p = len(modelo.params)  # Número de parámetros (incluyendo intercepto)

  covratio = (1 / (1 - leverage)) * ((n - p - 1 + studentized_residuals**2) / (n - p))**p

  # Imprimir resultados
  print("COVRATIO para cada observación:")
  print(covratio)

  # Identificar observaciones influyentes
  threshold = 3 * p / n
  influential = np.abs(covratio - 1) > threshold
  print("\nObservaciones influyentes (|COVRATIO - 1| > 3p/n):")
  print(np.where(influential)[0])

  return np.where(influential)[0]


def diagnostico_modelo_regresion(modelo, alpha=0.05, figsize=(15, 10)):
    """
    Realiza un diagnóstico completo de un modelo de regresión lineal (statsmodels).
    
    Parámetros:
    -----------
    modelo : result object de statsmodels (ej. resultado de sm.OLS(...).fit())
    alpha : float, nivel de significancia para los tests (default 0.05)
    figsize : tuple, tamaño de la figura para los gráficos.
    
    Retorna:
    --------
    df_resultados : pd.DataFrame con los estadísticos de los tests y su interpretación.
    """
    
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.api as sm
    from scipy import stats
    from statsmodels.stats.stattools import durbin_watson
    import statsmodels.stats.api as sms

    # 1. Extracción de datos del modelo
    fitted_vals = modelo.fittedvalues
    residuos = modelo.resid
    # Estandarización de residuos (residuo / raiz(MSE))
    dt_resid = np.sqrt(modelo.mse_resid)
    residuos_std = residuos / dt_resid
    
    # Obtenemos la variable dependiente (Target) real
    # En statsmodels OLS, model.endog es el target (Y)
    y_real = modelo.model.endog
    
    # DataFrame auxiliar para gráficos
    df_diag = pd.DataFrame({
        'Real': y_real,
        'Prediccion': fitted_vals,
        'Residuos': residuos,
        'Residuos_Std': residuos_std
    })

    # ==============================================================================
    # 2. GENERACIÓN DE GRÁFICOS
    # ==============================================================================
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=figsize)
    fig.suptitle('Diagnóstico de Residuos del Modelo', fontsize=16)

    # Gráfico 1: Predicción vs Real (Linealidad)
    sns.regplot(x=df_diag['Prediccion'], y=df_diag['Real'],
                scatter=True, ci=None, line_kws={'color': 'red'}, ax=axes[0,0])
    axes[0,0].set_title('Linealidad: Predicción vs Real')
    axes[0,0].set_xlabel('Valores Predichos')
    axes[0,0].set_ylabel('Valores Reales')

    # Gráfico 2: Predicción vs Residuos (Homocedasticidad)
    sns.regplot(x=df_diag['Prediccion'], y=df_diag['Residuos_Std'],
                scatter=True, ci=None, line_kws={'color': 'red'}, ax=axes[0,1])
    axes[0,1].axhline(y=0, color='black', linestyle='--')
    axes[0,1].set_title('Homocedasticidad: Predichos vs Residuos Std')
    axes[0,1].set_xlabel('Valores Predichos')
    axes[0,1].set_ylabel('Residuos Estandarizados')

    # Gráfico 3: Histograma de Residuos (Normalidad)
    sns.histplot(df_diag['Residuos_Std'], kde=True, stat="density", ax=axes[0,2])
    axes[0,2].set_title('Normalidad: Histograma de Residuos')

    # Gráfico 4: Q-Q Plot (Normalidad)
    sm.qqplot(residuos_std, line='45', fit=True, ax=axes[1,0])
    axes[1,0].set_title('Normalidad: Q-Q Plot')

    # Gráfico 5: Autocorrelación (ACF)
    sm.graphics.tsa.plot_acf(residuos, lags=min(20, len(residuos)//2 - 1), ax=axes[1,1])
    axes[1,1].set_title('Independencia: Autocorrelación')

    # Borramos el 6to gráfico vacío para limpieza visual
    fig.delaxes(axes[1,2])
    
    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 3. TESTS ESTADÍSTICOS
    # ==============================================================================
    resultados = []

    # A) Test de Shapiro-Wilk (Normalidad)
    # H0: Los residuos siguen una distribución normal
    stat_sw, p_val_sw = stats.shapiro(residuos)
    cumple_sw = p_val_sw > alpha
    resultados.append({
        'Test': 'Shapiro-Wilk (Normalidad)',
        'Hipótesis Nula (H0)': 'Residuos Normales',
        'Estadístico': stat_sw,
        'P-Valor': p_val_sw,
        'Cumple Hipótesis': 'Sí' if cumple_sw else 'No'
    })

    # B) Test de Breusch-Pagan (Homocedasticidad)
    # H0: La varianza de los errores es constante (Homocedasticidad)
    # Necesitamos la matriz de diseño (exog)
    exog = modelo.model.exog
    try:
        test_bp = sms.het_breuschpagan(residuos, exog)
        # El output es: (lm, lm_pvalue, fvalue, f_pvalue). Usamos lm_pvalue [1]
        p_val_bp = test_bp[1]
        cumple_bp = p_val_bp > alpha
        resultados.append({
            'Test': 'Breusch-Pagan (Homocedasticidad)',
            'Hipótesis Nula (H0)': 'Varianza Constante',
            'Estadístico': test_bp[0],
            'P-Valor': p_val_bp,
            'Cumple Hipótesis': 'Sí' if cumple_bp else 'No'
        })
    except Exception as e:
        # En casos simples univariantes a veces da error de dimensiones si no se maneja bien exog
        resultados.append({'Test': 'Breusch-Pagan', 'Resultado': 'Error en cálculo'})
        cumple_bp = False

    # C) Test de Durbin-Watson (Independencia / Autocorrelación)
    # H0: No hay autocorrelación de primer orden
    # Rango: 0 a 4. 2 es no correlación.
    # Regla general: 1.5 < DW < 2.5 se considera aceptable (independencia).
    stat_dw = durbin_watson(residuos)
    # No devuelve p-valor directo, usamos regla heurística
    cumple_dw = 1.5 <= stat_dw <= 2.5
    resultados.append({
        'Test': 'Durbin-Watson (Independencia)',
        'Hipótesis Nula (H0)': 'No Autocorrelación (stat ~ 2)',
        'Estadístico': stat_dw,
        'P-Valor': np.nan, # No aplica p-valor estándar
        'Cumple Hipótesis': 'Sí' if cumple_dw else 'No'
    })

    df_resultados = pd.DataFrame(resultados)
    
    # ==============================================================================
    # 4. COMENTARIOS Y CONCLUSIONES
    # ==============================================================================
    print("\n" + "="*50)
    print("CONCLUSIONES DEL DIAGNÓSTICO")
    print("="*50)
    
    # Comentario Normalidad
    if cumple_sw:
        print(f"✅ Normalidad: Los residuos parecen seguir una distribución normal (p={p_val_sw:.4f} > {alpha}).")
    else:
        print(f"❌ Normalidad: Se rechaza la hipótesis de normalidad (p={p_val_sw:.4f} < {alpha}).")
    
    # Comentario Homocedasticidad
    if cumple_bp:
        print(f"✅ Homocedasticidad: La varianza de los errores es constante (p={p_val_bp:.4f} > {alpha}).")
    else:
        print(f"❌ Homocedasticidad: Existen indicios de heterocedasticidad (varianza no constante).")
        
    # Comentario Independencia
    if cumple_dw:
        print(f"✅ Independencia: No parece haber autocorrelación severa (DW={stat_dw:.2f} está entre 1.5 y 2.5).")
    else:
        if stat_dw < 1.5:
            tipo = "positiva"
        else:
            tipo = "negativa"
        print(f"❌ Independencia: Posible autocorrelación {tipo} de los residuos (DW={stat_dw:.2f}).")
        
    print("="*50 + "\n")

    return df_resultados

def analisis_multicolinealidad(modelo, plot_corr=True, figsize=(10, 8)):
    """
    Realiza un diagnóstico de multicolinealidad basado en VIF y Número de Condición.
    
    Parámetros:
    -----------
    modelo : result object de statsmodels 
        Modelo de regresión lineal ya ajustado.
    plot_corr : bool
        Si True, genera un mapa de calor de correlaciones entre predictores.
    figsize : tuple
        Tamaño de la figura para el gráfico.
        
    Retorna:
    --------
    df_vif : pd.DataFrame
        Tabla con los valores VIF por variable y su interpretación.
    dict_global : dict
        Diccionario con el Número de Condición y su diagnóstico.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    
    # ==============================================================================
    # 1. EXTRACCIÓN DE DATOS
    # ==============================================================================
    # Matriz de diseño (Variables Explicativas)
    X = modelo.model.exog
    nombres_variables = modelo.model.exog_names
    
    # R^2 del modelo global (para el criterio comparativo)
    r2_modelo = modelo.rsquared
    
    # Umbral dinámico: 1 / (1 - R^2_modelo)
    # Si R^2 es 1, evitamos división por cero
    if r2_modelo < 1:
        vif_umbral_modelo = 1 / (1 - r2_modelo)
    else:
        vif_umbral_modelo = np.inf
    
    # ==============================================================================
    # 2. CÁLCULO DE VIF (Nivel Variable)
    # ==============================================================================
    datos_vif = []
    
    for i in range(X.shape[1]):
        # Calculamos VIF para la variable i
        vif_i = variance_inflation_factor(X, i)
        var_name = nombres_variables[i]
        
        # INTERPRETACIÓN SEGÚN TUS REGLAS
        # -------------------------------
        problemas = []
        
        # Criterio 1: VIF > 10
        es_alto = vif_i > 10
        if es_alto:
            problemas.append("VIF > 10")
            
        # Criterio 2: VIF > 1/(1-R^2_modelo)
        # Implica que la relación entre X's es mayor que entre X y Y
        es_mayor_modelo = vif_i > vif_umbral_modelo
        if es_mayor_modelo:
            problemas.append("VIF > 1/(1-R²)")
            
        # Conclusión
        if len(problemas) > 0:
            conclusion = f"Multicolinealidad ({' y '.join(problemas)})"
        else:
            conclusion = "Sin problemas evidentes"
            
        datos_vif.append({
            'Variable': var_name,
            'VIF': round(vif_i, 4),
            'Umbral Modelo (1/(1-R²))': round(vif_umbral_modelo, 4),
            '¿VIF > 10?': 'SÍ' if es_alto else 'No',
            '¿VIF > Umbral Modelo?': 'SÍ' if es_mayor_modelo else 'No',
            'Diagnóstico': conclusion
        })
    
    df_vif = pd.DataFrame(datos_vif)
    
    # ==============================================================================
    # 3. CÁLCULO DE NÚMERO DE CONDICIÓN (Nivel Global)
    # ==============================================================================
    # kappa = lambda_max / lambda_min
    cond_number = np.linalg.cond(X)
    
    # INTERPRETACIÓN SEGÚN TUS REGLAS
    # -------------------------------
    if cond_number < 100:
        diag_cond = "No hay problemas de multicolinealidad"
        severidad = "Ninguna"
    elif 100 <= cond_number < 1000:
        diag_cond = "Multicolinealidad MODERADA"
        severidad = "Moderada"
    else: # cond_number >= 1000
        diag_cond = "Multicolinealidad SEVERA"
        severidad = "Severa"

    # ==============================================================================
    # 4. VISUALIZACIÓN (Matriz de Correlación)
    # ==============================================================================
    if plot_corr:
        # Convertimos exog a DataFrame para facilitar el ploteo (excluyendo constante si es 1)
        df_X = pd.DataFrame(X, columns=nombres_variables)
        
        # Si existe la constante (intercepto), a veces se quita del heatmap por no aportar correlación
        if 'const' in df_X.columns and df_X['const'].nunique() == 1:
             df_X = df_X.drop(columns=['const'])
        
        plt.figure(figsize=figsize)
        # Mapa de calor de correlaciones absolutas (para ver intensidad)
        corr_matrix = df_X.corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', 
                    vmin=-1, vmax=1, center=0, square=True, linewidths=.5)
        plt.title('Matriz de Correlación entre Variables Explicativas')
        
        plt.show()

    # ==============================================================================
    # 5. SALIDA DE RESULTADOS
    # ==============================================================================
    print("-" * 60)
    print("DIAGNÓSTICO GLOBAL (NÚMERO DE CONDICIÓN)")
    print("-" * 60)
    print(f"Número de Condición (κ): {cond_number:,.2f}")
    print(f"Diagnóstico: {diag_cond}")
    print("-" * 60 + "\n")
    
    print("DIAGNÓSTICO POR VARIABLE (VIF)")
    
    return df_vif


def analisis_influencia(modelo, figsize=(15, 10)):
    """
    Realiza un análisis de influencia completo indicando el índice original de la observación.
    
    Parámetros:
    -----------
    modelo : statsmodels result
        Modelo de regresión ajustado.
    figsize : tuple
        Tamaño del lienzo de gráficos.
        
    Retorna:
    --------
    pd.DataFrame
        DataFrame filtrado mostrando solo las observaciones influyentes, 
        su Índice Original y la razón de su influencia.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from statsmodels.stats.outliers_influence import OLSInfluence
    
    # 1. Extracción de parámetros básicos
    n = modelo.nobs             
    p = len(modelo.params)      
    infl = modelo.get_influence()
    
    # --- NOVEDAD: Recuperamos el índice original del DataFrame de entrenamiento ---
    # Esto permite identificar la fila real (ej. ID cliente, Fecha, etc.)
    idx_original = modelo.model.data.row_labels
    
    # 2. Definición de Umbrales
    th_cook = 1.0
    th_dfbetas = 2.0 / np.sqrt(n)
    th_dffits = 2.0 * np.sqrt(p / n)
    th_cov_upper = 1.0 + (3.0 * p / n)
    th_cov_lower = 1.0 - (3.0 * p / n)
    
    # 3. Obtención de métricas
    cooks_d, _ = infl.cooks_distance
    dfbetas = infl.dfbetas
    dfbetas_names = modelo.model.exog_names
    max_dfbetas_val = np.max(np.abs(dfbetas), axis=1)
    dffits, _ = infl.dffits
    covratio = infl.cov_ratio
    
    # 4. Construcción del DataFrame de Resultados
    # Incluimos 'Index_Original' como primera columna
    df_res = pd.DataFrame({
        'Index_Original': idx_original, 
        'Cook_D': cooks_d,
        'DFFITS': dffits,
        'COVRATIO': covratio,
        'Max_Abs_DFBETA': max_dfbetas_val
    })
    
    # 5. Lógica de Detección de Influencia
    razones = []
    es_influyente = []
    
    for i in df_res.index:
        motivos = []
        
        # Criterio Cook
        if df_res.loc[i, 'Cook_D'] > th_cook:
            motivos.append(f"Cook > 1")
            
        # Criterio DFFITS
        if np.abs(df_res.loc[i, 'DFFITS']) > th_dffits:
            motivos.append(f"|DFFITS| > {th_dffits:.2f}")
            
        # Criterio COVRATIO
        val_cov = df_res.loc[i, 'COVRATIO']
        if (val_cov > th_cov_upper) or (val_cov < th_cov_lower):
            motivos.append(f"COVRATIO fuera rango ({th_cov_lower:.2f}, {th_cov_upper:.2f})")
            
        # Criterio DFBETAS
        if df_res.loc[i, 'Max_Abs_DFBETA'] > th_dfbetas:
            # Buscamos qué variables específicas fallan
            row_dfbetas = dfbetas[i, :]
            vars_afectadas = [dfbetas_names[j] for j, val in enumerate(row_dfbetas) if abs(val) > th_dfbetas]
            motivos.append(f"DFBETAS > {th_dfbetas:.2f} en: {vars_afectadas}")
            
        # Consolidación
        if len(motivos) > 0:
            es_influyente.append(True)
            razones.append(" | ".join(motivos))
        else:
            es_influyente.append(False)
            razones.append("Normal")
            
    df_res['Es_Influyente'] = es_influyente
    df_res['Diagnóstico'] = razones
    
    # Filtramos y reordenamos columnas
    df_relevantes = df_res[df_res['Es_Influyente']].copy()
    df_relevantes = df_relevantes[['Index_Original', 'Diagnóstico', 'Cook_D', 'DFFITS', 'COVRATIO', 'Max_Abs_DFBETA']]
    
    # ==============================================================================
    # 6. GENERACIÓN DE GRÁFICOS (LIENZO)
    # ==============================================================================
    # Nota: En los gráficos usamos el índice posicional (0, 1, 2...) en el eje X para
    # mantener la legibilidad, pero el usuario puede buscar el punto en la tabla.
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f'Análisis de Influencia (n={n}, p={p})', fontsize=16)
    
    indices_posicionales = range(len(df_res)) # 0 a n-1

    # GRÁFICO 1: Distancia de Cook
    axes[0, 0].vlines(indices_posicionales, 0, cooks_d, color='gray', alpha=0.7)
    axes[0, 0].scatter(indices_posicionales, cooks_d, alpha=0.7)
    axes[0, 0].axhline(y=th_cook, color='r', linestyle='--', label='Umbral = 1')
    axes[0, 0].set_title("Distancia de Cook")
    axes[0, 0].set_ylabel("Cook's D")

    # GRÁFICO 2: DFFITS
    axes[0, 1].scatter(indices_posicionales, dffits, alpha=0.7)
    axes[0, 1].axhline(y=th_dffits, color='r', linestyle='--', label=f'+/- {th_dffits:.2f}')
    axes[0, 1].axhline(y=-th_dffits, color='r', linestyle='--')
    axes[0, 1].set_title("DFFITS")
    axes[0, 1].set_ylabel("DFFITS")

    # GRÁFICO 3: COVRATIO
    axes[1, 0].scatter(indices_posicionales, covratio, alpha=0.7)
    axes[1, 0].axhline(y=1, color='k', alpha=0.3)
    axes[1, 0].axhline(y=th_cov_upper, color='r', linestyle='--', label=f'Lim {th_cov_upper:.2f}')
    axes[1, 0].axhline(y=th_cov_lower, color='r', linestyle='--', label=f'Lim {th_cov_lower:.2f}')
    axes[1, 0].set_title("COVRATIO")
    axes[1, 0].set_ylabel("CovRatio")

    # GRÁFICO 4: DFBETAS
    axes[1, 1].scatter(indices_posicionales, max_dfbetas_val, alpha=0.7, color='green')
    axes[1, 1].axhline(y=th_dfbetas, color='r', linestyle='--', label=f'Umbral {th_dfbetas:.2f}')
    axes[1, 1].set_title("Max |DFBETAS|")
    axes[1, 1].set_ylabel("Max DFBETA")

    plt.tight_layout()
    plt.show()
    
    return df_relevantes

def ancova_selection(mod, metrica, datos):

    """
    Evalúa la métrica considerada para un conjunto de modelos.

    Parameters
    ----------
    mod: lista
    metrica: str
        Métrica utilizada para seleccionar el modelo. Debe ser una de las
        siguientes opciones: 'aic', 'bic'.
    datos: pdDataFrame
        Conjunto de datos sobre los que evaluar los modelos

    Returns
    -------
    modelo: list
        modelo con el mejor valor de la métrica.
    """

    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    valores = []

    if metrica == 'aic':
      for i in range(len(mod)):
        ajuste = smf.ols(mod[i], data = datos).fit()
        valores.append(round(getattr(ajuste, metrica),4))
        pos = valores.index(min(valores))
    if metrica == 'bic':
      for i in range(len(mod)):
        ajuste = smf.ols(mod[i], data = datos).fit()
        valores.append(round(getattr(ajuste, metrica),4))
        pos = valores.index(min(valores))

    return mod[pos]

def diagnostico_anova(modelo, figsize=(10, 8)):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.api as sm
    import scipy.stats as stats
    # 1. Obtención de datos básicos
    df = modelo.model.data.frame.copy()
    target = modelo.model.endog_names

    # Detectar el factor o variables categóricas explicativas
    try:
        factores = list(modelo.model.data.design_info.term_names)
        if 'Intercept' in factores:
            factores.remove('Intercept')
    except AttributeError:
        exog_names = modelo.model.exog_names
        factores = []
        for name in exog_names:
            if name == 'Intercept':
                continue
            base_name = name.split('[')[0]
            if base_name not in factores:
                factores.append(base_name)

    if not factores:
        print("No se detectaron factores en el modelo.")
        return

    # Si hay múltiples factores, creamos una columna combinada para agrupar
    if len(factores) > 1:
        df['Grupo_Combinado'] = df[factores].astype(str).agg(' & '.join, axis=1)
        grupo_col = 'Grupo_Combinado'
    else:
        grupo_col = factores[0]

    residuos = modelo.resid
    # Residuos estandarizados estables
    influence = modelo.get_influence()
    residuos_est = influence.resid_studentized_internal

    # 2. Creación del grid de gráficos (2x2)
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Gráfico 1: Homogeneidad de varianza
    sns.boxplot(data=df, x=grupo_col, y=residuos_est, ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title("Gráfico de homogeneidad", fontsize=10)
    axes[0, 0].set_xlabel(grupo_col)
    axes[0, 0].set_ylabel("Residuos Estandarizados")
    axes[0, 0].axhline(0, color='red', linestyle='--', alpha=0.7)
    
    # Solución al UserWarning: se configuran primero las posiciones fijas de los ticks
    ticks = np.arange(len(df[grupo_col].unique()))
    axes[0, 0].set_xticks(ticks)
    axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=30, ha='right')

    # Gráfico 2: QQ-plot
    sm.qqplot(residuos_est, line='45', fit=True, ax=axes[0, 1])
    axes[0, 1].set_title("Normalidad", fontsize=10)
    axes[0, 1].set_xlabel("Cuantiles Teóricos")
    axes[0, 1].set_ylabel("Cuantiles de los Residuos")

    # Gráfico 3: Distancias de Cook
    cooks_d = influence.cooks_distance[0]
    axes[1, 0].stem(np.arange(len(cooks_d)), cooks_d, markerfmt=",")
    axes[1, 0].axhline(y=1.0, color='red', linestyle='--', label='Umbral = 1')
    axes[1, 0].set_title("Puntos influyentes", fontsize=10)
    axes[1, 0].set_xlabel("Índice de la Observación")
    axes[1, 0].set_ylabel("Distancia de Cook")
    axes[1, 0].legend()

    # Gráfico 4: Histograma con curva normal superpuesta
    sns.histplot(residuos_est, kde=False, stat="density", ax=axes[1, 1], color='skyblue', edgecolor='black')
    # Curva normal teórica teórica N(0, 1)
    x_range = np.linspace(residuos_est.min() - 1, residuos_est.max() + 1, 100)
    axes[1, 1].plot(x_range, stats.norm.pdf(x_range, 0, 1), color='red', linewidth=2, label='Normal teórica')
    axes[1, 1].set_title("Distribucion de residuos", fontsize=10)
    axes[1, 1].set_xlabel("Residuos Estandarizados")
    axes[1, 1].set_ylabel("Densidad")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.show()

    # 3. Pruebas de hipótesis estadísticas y armado de la Tabla final
    tabla_res = []

    # Agrupamos los datos por los niveles del factor explicativo
    grupos_data = [group[target].values for name, group in df.groupby(grupo_col)]

    # A. Test de Homocedasticidad (Levene)
    try:
        stat_levene, p_levene = stats.levene(*grupos_data)
        conclusion_levene = "Homocedasticidad (H0)" if p_levene >= 0.05 else "Varianzas Diferentes (H1)"
        tabla_res.append({
            "Test": "Levene (Homocedasticidad)",
            "Ámbito": "Global (Entre combinaciones)",
            "P-Valor": round(p_levene, 4),
            "Conclusión": conclusion_levene
        })
    except Exception as e:
        tabla_res.append({
            "Test": "Levene (Homocedasticidad)",
            "Ámbito": "Global (Entre combinaciones)",
            "P-Valor": np.nan,
            "Conclusión": f"Error en el cálculo: {str(e)}"
        })

    # B. Test de Normalidad (Shapiro-Wilk) por nivel/grupo
    for name, group in df.groupby(grupo_col):
        valores_grupo = group[target].values
        if len(valores_grupo) >= 3:
            stat_shapiro, p_shapiro = stats.shapiro(valores_grupo)
            conclusion_shapiro = "Normal (H0)" if p_shapiro >= 0.05 else "No Normal (H1)"
            tabla_res.append({
                "Test": "Shapiro-Wilk (Normalidad)",
                "Ámbito": f"Grupo: {name}",
                "P-Valor": round(p_shapiro, 4),
                "Conclusión": conclusion_shapiro
            })
        else:
            tabla_res.append({
                "Test": "Shapiro-Wilk (Normalidad)",
                "Ámbito": f"Grupo: {name}",
                "P-Valor": np.nan,
                "Conclusión": "Insuficientes muestras (n < 3)"
            })

    df_resultados = pd.DataFrame(tabla_res)
    display(df_resultados)





def prediccion_anova(modelo, func=None, figsize=(13, 5.5)):
    """
    Calcula las predicciones de un modelo ANOVA y representa gráficamente los valores estimados
    con sus intervalos de confianza (95%) siguiendo un estilo de puntos y barras de error.

    Parámetros:
    - modelo: Modelo statsmodels ajustado.
    - func: String que indica la transformación inversa a aplicar ('log', 'inverse', 'raiz', 'raiz_inverse').
    - figsize: Tamaño de la figura.
    """
    import re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    # 1. Obtener datos y extraer los nombres limpios de los factores explicativos
    df_orig = modelo.model.data.frame.copy()
    target = modelo.model.endog_names

    try:
        terminos = list(modelo.model.data.design_info.term_names)
    except AttributeError:
        terminos = [name for name in modelo.model.exog_names if name != 'Intercept']

    factores = []
    for term in terminos:
        if term == 'Intercept':
            continue
        for p in term.split(':'):
            p_clean = re.sub(r"\[.*?\].*", "", p)
            match = re.search(r"C\((.*?)\)", p_clean)
            var_name = match.group(1) if match else p_clean
            if var_name in df_orig.columns and var_name not in factores:
                factores.append(var_name)

    if not factores:
        print("No se detectaron factores explicativos en el modelo.")
        return

    # 2. Calcular predicciones e intervalos de confianza (95%) desde el modelo
    pred_summary = modelo.get_prediction().summary_frame(alpha=0.05)
    df_pred = df_orig[factores].copy()
    df_pred['media_mod'] = pred_summary['mean']
    df_pred['ci_low_mod'] = pred_summary['mean_ci_lower']
    df_pred['ci_high_mod'] = pred_summary['mean_ci_upper']

    # Agrupar por combinaciones únicas de factores (elimina duplicados por réplica)
    df_resumen_plot = df_pred.drop_duplicates(subset=factores).sort_values(by=factores).reset_index(drop=True)

    # 3. Aplicar la función de contratransformación a la media y a los límites del IC
    def aplicar_inversa(val):
        if func == "log":
            return np.exp(val)
        elif func == "inverse":
            return 1.0 / val
        elif func == "raiz":
            return val ** 2
        elif func == "raiz_inverse":
            return 1.0 / (val ** 2)
        return val

    if func is not None:
        df_resumen_plot['media_orig'] = aplicar_inversa(df_resumen_plot['media_mod'])
        c1 = aplicar_inversa(df_resumen_plot['ci_low_mod'])
        c2 = aplicar_inversa(df_resumen_plot['ci_high_mod'])
        # Aseguramos que low <= media <= high (necesario para funciones decrecientes como 'inverse')
        df_resumen_plot['ci_low_orig'] = np.minimum(c1, c2)
        df_resumen_plot['ci_high_orig'] = np.maximum(c1, c2)
        titulo_derecha = f"Predicción ({func.capitalize()})"
    else:
        df_resumen_plot['media_orig'] = df_resumen_plot['media_mod']
        df_resumen_plot['ci_low_orig'] = df_resumen_plot['ci_low_mod']
        df_resumen_plot['ci_high_orig'] = df_resumen_plot['ci_high_mod']
        titulo_derecha = "Predicción (Escala Modelo)"

    # 4. Mostrar tabla resumen de predicciones promedio por grupo
    print("--- TABLA DE PREDICCIONES POR NIVEL (ESCALA ORIGINAL Y/O TRANSFORMADA) ---")
    if func is not None:
        tabla_mostrar = df_resumen_plot[factores + ['media_orig', 'ci_low_orig', 'ci_high_orig', 'media_mod']].copy()
        tabla_mostrar.columns = factores + [
            'Media Predicha (Original)', 'IC 95% Inf (Original)', 'IC 95% Sup (Original)', 'Media Predicha (Modelo)'
        ]
    else:
        tabla_mostrar = df_resumen_plot[factores + ['media_orig', 'ci_low_orig', 'ci_high_orig']].copy()
        tabla_mostrar.columns = factores + [
            'Media Predicha', 'IC 95% Inf', 'IC 95% Sup'
        ]
    display(tabla_mostrar)

    # 5. Función auxiliar para dibujar cada panel con el estilo punto + barras de error
    def dibujar_panel(ax, col_y, col_low, col_high, titulo):
        colores = sns.color_palette("tab10")
        x_factor = factores[0]
        x_niveles = list(df_resumen_plot[x_factor].unique())
        x_pos_map = {nivel: idx for idx, nivel in enumerate(x_niveles)}

        if len(factores) == 1:
            for idx, nivel in enumerate(x_niveles):
                fila = df_resumen_plot[df_resumen_plot[x_factor] == nivel].iloc[0]
                y_val = fila[col_y]
                yerr_low = y_val - fila[col_low]
                yerr_high = fila[col_high] - y_val
                ax.errorbar(
                    idx, y_val, yerr=[[yerr_low], [yerr_high]],
                    fmt='o', markersize=8, capsize=5, capthick=1.8, elinewidth=1.8,
                    color=colores[idx % len(colores)]
                )
        else:
            hue_factor = factores[1]
            # Si hay más de 2 factores, combinamos del 2º en adelante para la leyenda
            if len(factores) > 2:
                df_resumen_plot['_hue_comb'] = df_resumen_plot[factores[1:]].astype(str).agg(' & '.join, axis=1)
                hue_factor = '_hue_comb'
                hue_title = ' & '.join(factores[1:])
            else:
                hue_title = factores[1]

            hue_niveles = list(df_resumen_plot[hue_factor].unique())
            for h_idx, h_nivel in enumerate(hue_niveles):
                sub = df_resumen_plot[df_resumen_plot[hue_factor] == h_nivel]
                x_coords = [x_pos_map[val] for val in sub[x_factor]]
                y_vals = sub[col_y].values
                yerr_low = y_vals - sub[col_low].values
                yerr_high = sub[col_high].values - y_vals

                ax.errorbar(
                    x_coords, y_vals, yerr=[yerr_low, yerr_high],
                    fmt='o', markersize=8, capsize=5, capthick=1.8, elinewidth=1.8,
                    color=colores[h_idx % len(colores)], label=str(h_nivel)
                )
            ax.legend(title=hue_title, frameon=True, facecolor='white', framealpha=0.9)

        ax.set_xticks(range(len(x_niveles)))
        ax.set_xticklabels([str(n) for n in x_niveles])
        ax.set_xlabel(x_factor)
        ax.set_ylabel("Respuesta")
        ax.set_title(titulo, fontsize=12)
        ax.grid(True, linestyle='-', alpha=0.35)
        ax.set_axisbelow(True)

    # 6. Representación gráfica
    if func is not None:
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=figsize)
        dibujar_panel(axes[0], 'media_mod', 'ci_low_mod', 'ci_high_mod', "Predicción (Escala Modelo)")
        dibujar_panel(axes[1], 'media_orig', 'ci_low_orig', 'ci_high_orig', titulo_derecha)
    else:
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=figsize)
        dibujar_panel(ax, 'media_orig', 'ci_low_orig', 'ci_high_orig', "Predicción (Escala Modelo)")

    plt.tight_layout()
    plt.show()

def estandarizar(df, lista_variables):
  """
  Estandariza las variables en el dataframe df, detalladas en la lista lista_variables.

  Parámetros:
    - df: base de datos
    - lista_variables: lista con los nombres de las variables numéricas a estandarizar
  Devuelve el mismo dataframe con una columna adicional por cada una de las contenidas en
  la lista, identificadas con el sufijo '_est'.
  """
  # Recorremos la lista con las variables numéricas
  for i in lista_variables:
    # para cada variable "i", le añadimos el sufijo _est.
    df[f"{i}_est"] = (df[i] - df[i].mean())/df[i].std()

def diagnostico_ancova(modelo, figsize=(16, 6)):
    """
    Realiza el diagnóstico de un modelo ANCOVA con gráficos detallados por grupo.
    Detecta automáticamente qué predictoras son factores y cuáles covariables
    numéricas. Compatible con statsmodels 0.14 y posteriores (no usa `design_info`).

    Parámetros:
    -----------
    modelo : statsmodels result
        Modelo ajustado (con smf.ols y fórmula, o con sm.OLS y matriz de diseño).
    figsize : tuple (ancho, alto)
        Tamaño del lienzo.
        - Se aplica directamente a la Figura General.
        - Para la Figura Detallada, se usa el 'ancho', pero la 'altura' se
          ajusta dinámicamente según la cantidad de grupos.

    Retorna:
    --------
    pd.DataFrame
        Tabla con los resultados de los tests de hipótesis (Levene y K-S).
    """
    import re
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import statsmodels.api as sm
    from scipy import stats
    from statsmodels.stats.outliers_influence import OLSInfluence

    # ==============================================================================
    # 1. AUTO-DETECCIÓN: SEPARAR FACTORES vs COVARIABLES
    # ==============================================================================
    col_response = modelo.model.endog_names
    datos_modelo = modelo.model.data
    frame = getattr(datos_modelo, 'frame', None)
    con_formula = frame is not None

    if con_formula:
        df = frame.copy()
    else:
        # Modelo ajustado con sm.OLS(y, X): reconstruimos un DataFrame
        exog = getattr(datos_modelo, 'orig_exog', None)
        if not isinstance(exog, pd.DataFrame):
            exog = pd.DataFrame(modelo.model.exog, columns=modelo.model.exog_names)
        df = exog.copy()
        df[col_response] = np.asarray(modelo.model.endog)

    columnas = set(df.columns)
    cols_factores, cols_covariables = [], []

    if con_formula:
        # --- Textos de los que extraer las variables (sin usar design_info) ---
        formula = getattr(modelo.model, 'formula', None)
        if isinstance(formula, str) and '~' in formula:
            textos = [formula.split('~', 1)[1]]
        else:
            textos = None
            for attr in ('design_info', 'model_spec'):      # statsmodels antiguo / nuevo
                info = getattr(datos_modelo, attr, None)
                if info is not None:
                    terminos = getattr(info, 'term_names', None) or \
                               [str(t) for t in getattr(info, 'terms', [])]
                    if terminos:
                        textos = [t for t in terminos if t != 'Intercept']
                        break
            if textos is None:                              # último recurso
                textos = [n.split('[')[0] for n in modelo.model.exog_names]

        vars_todas, vars_forzadas_factor = set(), set()
        for texto in textos:
            # C(var), C(var, Treatment(...)), C(Q("var"))  -> factor explícito
            for m in re.finditer(r"C\(\s*(?:Q\(\s*['\"](.+?)['\"]\s*\)|([A-Za-z_][\w\.]*))", texto):
                nombre = m.group(1) or m.group(2)
                if nombre in columnas:
                    vars_todas.add(nombre)
                    vars_forzadas_factor.add(nombre)
            # Q("nombre con espacios")
            for m in re.finditer(r"Q\(\s*['\"](.+?)['\"]\s*\)", texto):
                if m.group(1) in columnas:
                    vars_todas.add(m.group(1))
            # Resto de identificadores que sean columnas de los datos
            for tok in re.findall(r"[A-Za-z_][\w\.]*", texto):
                if tok in columnas:
                    vars_todas.add(tok)
        vars_todas.discard(col_response)

        for var in vars_todas:
            es_numerica = pd.api.types.is_numeric_dtype(df[var])
            es_binaria = es_numerica and set(df[var].dropna().unique()).issubset({0, 1})
            if (not es_numerica) or var in vars_forzadas_factor or es_binaria:
                cols_factores.append(var)
            else:
                cols_covariables.append(var)
    else:
        # Sin fórmula: columnas 0/1 = dummies de factores; resto = covariables
        for var in modelo.model.exog_names:
            if var.lower() in ('const', 'intercept'):
                continue
            if set(pd.Series(df[var]).dropna().unique()).issubset({0, 1}):
                cols_factores.append(var)
            else:
                cols_covariables.append(var)

    cols_factores.sort()
    cols_covariables.sort()

    print(f"Diagnóstico ANCOVA Detallado para: {col_response}")
    print("-" * 60)
    print(f"Factores (Grupos): {cols_factores}")
    print(f"Covariables:       {cols_covariables}")

    if not cols_factores:
        df['Grupo_Comb'] = "Global"
        nombre_factor_eje = "Global"
    elif not con_formula:
        # Dummies: el grupo es la dummy activa (o 'Referencia' si ninguna lo está)
        df['Grupo_Comb'] = [
            ' & '.join(v for v in cols_factores if fila[v] == 1) or 'Referencia'
            for _, fila in df[cols_factores].iterrows()
        ]
        nombre_factor_eje = "Dummies: " + ', '.join(cols_factores)
    elif len(cols_factores) > 1:
        df['Grupo_Comb'] = df[cols_factores].astype(str).agg(' & '.join, axis=1)
        nombre_factor_eje = f"Comb: {' & '.join(cols_factores)}"
    else:
        df['Grupo_Comb'] = df[cols_factores[0]].astype(str)
        nombre_factor_eje = cols_factores[0]

    print(f"Agrupación visual: {nombre_factor_eje}")
    print("-" * 60)

    # ==============================================================================
    # 2. CÁLCULO DE RESIDUOS
    # ==============================================================================
    prediccion = modelo.fittedvalues
    dt_resid = np.sqrt(modelo.mse_resid)
    residuos_std = modelo.resid / dt_resid

    indices_modelo = getattr(datos_modelo, 'row_labels', None)
    if indices_modelo is not None and set(indices_modelo).issubset(df.index):
        df_diag = df.loc[indices_modelo].copy()
    else:
        df_diag = df.iloc[:len(prediccion)].copy()

    df_diag['Prediccion'] = np.asarray(prediccion)
    df_diag['Residuos_Std'] = np.asarray(residuos_std)
    df_diag['Residuos'] = np.asarray(modelo.resid)

    grupos_unicos = np.sort(df_diag['Grupo_Comb'].unique())
    n_grupos = len(grupos_unicos)

    # ==============================================================================
    # 3. GENERACIÓN DE GRÁFICOS
    # ==============================================================================

    # --- FIGURA 1: DIAGNÓSTICO GLOBAL ---
    fig1, ax1 = plt.subplots(1, 2, figsize=figsize)
    fig1.suptitle(f'Diagnóstico General: {col_response}', fontsize=16)

    # A) Homogeneidad (Boxplots)
    sns.boxplot(
        data=df_diag, x='Grupo_Comb', y='Residuos_Std', hue='Grupo_Comb',
        legend=False, palette="viridis", order=grupos_unicos, ax=ax1[0]
    )
    ax1[0].axhline(y=0, color='red', linestyle='--')
    ax1[0].set_title(f'Homogeneidad de Varianzas ({nombre_factor_eje})')
    ax1[0].set_xlabel('')
    ax1[0].set_ylabel('Residuos Std')
    ax1[0].tick_params(axis='x', rotation=45)

    # B) Distancia de Cook
    infl = OLSInfluence(modelo)
    (c, p) = infl.cooks_distance
    ax1[1].stem(np.arange(len(c)), np.asarray(c), markerfmt=",")
    ax1[1].set_title('Puntos Influyentes: Distancia de Cook')
    ax1[1].set_ylabel('Distancia Cook')
    ax1[1].axhline(y=1, color='r', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

    # --- FIGURA 2: DETALLE POR GRUPO ---
    ancho_fig = figsize[0]
    alto_fila = 4
    alto_total = alto_fila * n_grupos

    fig2, ax2 = plt.subplots(nrows=n_grupos, ncols=2, figsize=(ancho_fig, alto_total), squeeze=False)
    fig2.suptitle(f'Diagnóstico Detallado por Grupo: {nombre_factor_eje}', fontsize=16, y=1.005)

    for i, grupo in enumerate(grupos_unicos):
        subset = df_diag[df_diag['Grupo_Comb'] == grupo]

        # Columna 0: Q-Q Plot
        if len(subset) >= 2:
            sm.qqplot(subset['Residuos_Std'], line='45', fit=True, ax=ax2[i, 0])
        ax2[i, 0].set_title(f'Normalidad (Q-Q): {grupo}', fontsize=11, fontweight='bold')
        ax2[i, 0].set_ylabel('Cuartiles Muestrales')

        # Columna 1: Residuos vs Predicción
        sns.scatterplot(x=subset['Prediccion'], y=subset['Residuos_Std'], ax=ax2[i, 1],
                        color='steelblue', s=60, alpha=0.8)
        ax2[i, 1].axhline(y=0, color='red', linestyle='--')
        ax2[i, 1].set_title(f'Residuos vs Predicción: {grupo}', fontsize=11, fontweight='bold')
        ax2[i, 1].set_ylabel('Residuos Std')
        ax2[i, 1].set_xlabel('Valor Predicho')
        ax2[i, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # ==============================================================================
    # 4. TESTS ESTADÍSTICOS (K-S y Levene)
    # ==============================================================================
    resultados_tests = []

    # Levene Global
    lista_residuos_grupos = [df_diag[df_diag['Grupo_Comb'] == g]['Residuos'] for g in grupos_unicos]

    if len(lista_residuos_grupos) > 1:
        stat_levene, p_levene = stats.levene(*lista_residuos_grupos, center='median')
        concl_levene = 'Varianzas Iguales (H0)' if p_levene > 0.05 else 'Varianzas Diferentes (H1)'
    else:
        stat_levene, p_levene = (np.nan, np.nan)
        concl_levene = "N/A (1 solo grupo)"

    resultados_tests.append({
        'Test': 'Levene (Homocedasticidad)',
        'Ámbito': f'Global: {nombre_factor_eje}',
        'P-Valor': round(p_levene, 4) if not np.isnan(p_levene) else "-",
        'Conclusión': concl_levene
    })

    # Kolmogorov-Smirnov por Grupo
    for g in grupos_unicos:
        datos_grupo = df_diag[df_diag['Grupo_Comb'] == g]['Residuos']

        if len(datos_grupo) >= 3:
            media_g = np.mean(datos_grupo)
            std_g = np.std(datos_grupo, ddof=1)
            stat_ks, p_ks = stats.kstest(datos_grupo, 'norm', args=(media_g, std_g))
            concl = 'Normal (H0)' if p_ks > 0.05 else 'No Normal (H1)'
        else:
            p_ks = np.nan
            concl = f"N={len(datos_grupo)} (Insuficiente)"

        resultados_tests.append({
            'Test': 'Kolmogorov-Smirnov',
            'Ámbito': f'Grupo: {g}',
            'P-Valor': round(p_ks, 4) if not np.isnan(p_ks) else "-",
            'Conclusión': concl
        })

    return pd.DataFrame(resultados_tests)

def gof_test(fit):
    '''
    Evalúa el test Chi-cuadrado de la deviance (Bondad de ajuste).
    
    Hipótesis:
    H0: El modelo ajusta bien a los datos.
    H1: El modelo no ajusta bien a los datos.
    
    Parámetros:
    -----------
    fit : statsmodels result
        Modelo GLM ajustado (binomial/poisson).
        
    Retorna:
    --------
    float
        El p-valor del test.
    '''
    import scipy.stats as stats

    # 1. Extraemos la Deviance y los Grados de Libertad de los residuos
    deviance = fit.deviance
    df_resid = fit.df_resid
    
    # 2. Cálculo del P-Valor
    # Calculamos la probabilidad de encontrar una deviance mayor a la observada.
    pvalor = stats.chi2.sf(deviance, df_resid)
    
    # 3. Presentación de resultados
    print("-" * 40)
    print("Test de Bondad de Ajuste (Deviance)")
    print("-" * 40)
    print(f"Deviance del Modelo: {deviance:.4f}")
    print(f"Grados de Libertad:  {df_resid}")
    print(f"P-Valor:             {pvalor:.4f}")
    print("-" * 40)
    
    if pvalor > 0.05:
        print("✅ CONCLUSIÓN: El modelo AJUSTA BIEN (No rechazamos H0).")
        print("   No hay diferencia significativa entre el modelo ajustado y los datos.")
    else:
        print("⚠️ CONCLUSIÓN: El modelo NO AJUSTA bien (Rechazamos H0).")
        print("   Existe una discrepancia significativa con los datos observados.")
        
    return pvalor

def selection_glm(formulas, datos, metrica='aic', familia=sm.families.Binomial()):
    """
    Evalúa un conjunto de fórmulas para modelos GLM y selecciona el mejor según AIC o BIC.
    
    Parámetros:
    -----------
    formulas : list of str
        Lista de strings con las fórmulas a evaluar (ej: ['y ~ x1', 'y ~ x1 + x2']).
    datos : pd.DataFrame
        Conjunto de datos.
    metrica : str
        'aic' o 'bic'.
    familia : statsmodels.families
        Familia del GLM (por defecto Binomial, útil para regresión logística).
        
    Retorna:
    --------
    str
        La fórmula del mejor modelo.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    resultados = []
    nombre_metrica = metrica.upper()
    
    print(f"--- Selección de Modelos GLM ({nombre_metrica}) ---")
    print(f"Total de modelos a evaluar: {len(formulas)}")
    
    for i, formula in enumerate(formulas):
        try:
            # Ajustamos el modelo
            modelo = smf.glm(formula=formula, data=datos, family=familia).fit()
            
            # Obtenemos el valor de la métrica
            # Nota: En statsmodels GLM, el BIC basado en log-likelihood suele llamarse 'bic_llf'
            if metrica.lower() == 'bic':
                valor = modelo.bic_llf
            else:
                valor = modelo.aic
            
            resultados.append({
                'ID': i,
                'Formula': formula,
                nombre_metrica: valor,
                'Gl_Resid': modelo.df_resid
            })
            
        except Exception as e:
            print(f"⚠️ Error al ajustar modelo {formula}: {e}")

    # Convertimos a DataFrame para ordenar y visualizar
    df_res = pd.DataFrame(resultados)
    
    if df_res.empty:
        return None

    # Ordenamos de menor a mayor (menor AIC/BIC es mejor)
    df_res = df_res.sort_values(by=nombre_metrica, ascending=True).reset_index(drop=True)
    
    # Calculamos el Delta (diferencia respecto al mejor)
    mejor_valor = df_res.iloc[0][nombre_metrica]
    df_res['Delta'] = df_res[nombre_metrica] - mejor_valor
    
    # Mostramos la tabla
    print("-" * 80)
    # Formato de impresión limpio
    print(df_res[['ID', 'Formula', nombre_metrica, 'Delta']].to_string(index=False))
    print("-" * 80)
    
    mejor_formula = df_res.iloc[0]['Formula']
    print(f"✅ Mejor Modelo: {mejor_formula}")
    print(f"   {nombre_metrica}: {mejor_valor:.4f}")
    
    return mejor_formula

def compara_deviance(fit_reducido, fit_completo):
    '''
    Realiza el Test de la Deviance (Likelihood Ratio Test) para comparar dos modelos anidados.
    
    Hipótesis:
    H0: El modelo reducido es suficiente (la complejidad extra no mejora significativamente).
    H1: El modelo completo es significativamente mejor.
    
    Parámetros:
    -----------
    fit_reducido : statsmodels result
        Modelo con menos parámetros (más simple).
    fit_completo : statsmodels result
        Modelo con más parámetros (más complejo).
        
    Retorna:
    --------
    float
        P-valor del test.
    '''
    import scipy.stats as stats

    # 1. Calcular diferencias
    # Nota: La deviance del modelo reducido siempre es mayor (peor ajuste) que la del completo.
    # Si el usuario los introduce al revés, corregimos automáticamente.
    
    dev_diff = fit_reducido.deviance - fit_completo.deviance
    df_diff = fit_reducido.df_resid - fit_completo.df_resid
    
    # Si el usuario pasó los modelos en orden inverso (primero el complejo), invertimos los valores
    if df_diff < 0:
        dev_diff = -dev_diff
        df_diff = -df_diff
    
    # Validación simple
    if df_diff == 0:
        print("⚠️ Error: Los modelos tienen los mismos grados de libertad (no están anidados o son iguales).")
        return np.nan

    # 2. Cálculo del P-Valor
    pvalor = stats.chi2.sf(dev_diff, df_diff)
    
    # 3. Reporte de Resultados
    print("-" * 60)
    print("Test de la Deviance (Comparación de Modelos Anidados)")
    print("-" * 60)
    print(f"Diferencia de Deviance (Estadístico): {dev_diff:.4f}")
    print(f"Diferencia de Grados de Libertad:     {df_diff:.0f}")
    print(f"P-Valor:                              {pvalor:.4f}")
    print("-" * 60)
    
    if pvalor < 0.05:
        print("✅ Resultado Significativo (Rechazamos H0)")
        print("   El modelo COMPLETO mejora significativamente el ajuste.")
        print("   -> Recomendación: Quedarse con el modelo MÁS COMPLEJO.")
    else:
        print("❌ Resultado No Significativo (No rechazamos H0)")
        print("   El modelo completo no aporta una mejora sustancial.")
        print("   -> Recomendación: Quedarse con el modelo REDUCIDO (Parsimonia).")
        
    return pvalor

def evaluacion_logistica(modelo, categorias_lista, categoria_uno):
    """
    Genera una evaluación visual completa para un modelo logístico en un Grid 2x2.
    
    Salida Gráfica:
    - Arriba Izq: Matriz de Confusión (Blues, %).
    - Arriba Der: Informe de Clasificación (Blues, Heatmap).
    - Abajo Izq: Curva ROC.
    - Abajo Der: Vacio (o texto de resumen).
    
    Parámetros:
    -----------
    modelo : statsmodels result
        Modelo GLM ajustado.
    categorias_lista : list
        Lista con los nombres de las categorías [Clase 0, Clase 1].
    categoria_uno : str
        Nombre de la categoría considerada como 'Positiva' (Valor 1).
    """
    
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay, 
                             classification_report, roc_curve, roc_auc_score, 
                             accuracy_score)

    # 1. PREPARACIÓN DE DATOS
    # -----------------------
    y_real = modelo.model.endog
    prob_pred = modelo.predict()
    clasif_pred = (prob_pred > 0.5).astype(int)
    
    if categorias_lista[1] != categoria_uno:
        print(f"⚠️ Aviso: '{categoria_uno}' debe estar en la posición 1 de la lista.")

    # 2. CONFIGURACIÓN DEL LIENZO (2x2)
    # ---------------------------------
    # Aumentamos figsize para que quepa bien el 2x2
    fig, ax = plt.subplots(2, 2, figsize=(12, 12))
    
    # Aplanamos el array de ejes para acceder fácil (0, 1, 2, 3)
    ax = ax.flatten() 
    
    plt.suptitle(f"Evaluación del Modelo: Clase Positiva = {categoria_uno}", fontsize=18, fontweight='bold', y=0.95)
    
    # Estilos de fuente
    title_size = 14
    label_size = 12
    tick_size = 11
    
    # --- GRÁFICO 1: MATRIZ DE CONFUSIÓN (Arriba Izquierda) ---
    cm = confusion_matrix(y_real, clasif_pred, normalize='true')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=categorias_lista)
    
    # Plot en ax[0]
    disp.plot(cmap='Blues', ax=ax[0], values_format='.1%')
    
    # Ajustes estéticos manuales
    ax[0].set_title('1. Matriz de Confusión (Norm. filas)', fontsize=title_size)
    ax[0].set_xlabel('Etiqueta Predicha', fontsize=label_size)
    ax[0].set_ylabel('Etiqueta Real', fontsize=label_size)
    ax[0].tick_params(labelsize=tick_size)
    
    # Aumentar tamaño de los textos dentro de la matriz
    for text in disp.text_.ravel():
        text.set_fontsize(14)
    
    # --- GRÁFICO 2: INFORME DE CLASIFICACIÓN (Arriba Derecha) ---
    report_dict = classification_report(y_real, clasif_pred, target_names=categorias_lista, output_dict=True)
    df_report = pd.DataFrame(report_dict).transpose()
    
    # Limpieza (sin support ni accuracy)
    df_heatmap = df_report.drop(columns=['support'], errors='ignore')
    if 'accuracy' in df_heatmap.index:
        df_heatmap = df_heatmap.drop(index=['accuracy'])
    
    # Plot en ax[1] con annot_kws para tamaño de letra
    sns.heatmap(df_heatmap, annot=True, cmap='Blues', vmin=0, vmax=1, 
                fmt='.3f', ax=ax[1], cbar=False, annot_kws={"size": 14})
    
    ax[1].set_title('2. Informe de Clasificación (Métricas)', fontsize=title_size)
    ax[1].tick_params(axis='y', rotation=0, labelsize=tick_size)
    ax[1].tick_params(axis='x', labelsize=tick_size)

    # --- GRÁFICO 3: CURVA ROC (Abajo Izquierda) ---
    auc_valor = roc_auc_score(y_real, prob_pred)
    fpr, tpr, thresholds = roc_curve(y_real, prob_pred)
    
    # Plot en ax[2]
    sns.lineplot(x=fpr, y=tpr, ax=ax[2], color='darkorange', lw=3, label=f'AUC = {auc_valor:.3f}')
    ax[2].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    
    ax[2].set_title('3. Curva ROC', fontsize=title_size)
    ax[2].set_xlabel('1 - Especificidad (FPR)', fontsize=label_size)
    ax[2].set_ylabel('Sensibilidad (TPR)', fontsize=label_size)
    ax[2].tick_params(labelsize=tick_size)
    ax[2].legend(loc="lower right", fontsize=12)
    ax[2].grid(True, alpha=0.3)
    
    # --- GRÁFICO 4: VACÍO (Abajo Derecha) ---
    # Como solo tenemos 3 gráficos, apagamos el 4º cuadrante para que quede limpio
    ax[3].axis('off')
    
    # Opcional: Poner el Accuracy global en el hueco vacío
    acc_val = accuracy_score(y_real, clasif_pred)
    ax[3].text(0.5, 0.5, f"Exactitud Global\n(Accuracy)\n\n{acc_val:.4f}", 
               horizontalalignment='center', verticalalignment='center', 
               fontsize=20, color='navy', weight='bold')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajuste para que el suptitle no choque
    plt.show()


# Función para conseguir el listado con todos los modelos alternativos posibles
def potencia(vars):
    """Calcula y devuelve todas las combinaciones de variables en
     una lista c (univariantes, bivariantes, trivariantes, ...).
    """
    import statsmodels.api as sm
    # Evaluación
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    from sklearn.metrics import accuracy_score, classification_report
    
    if len(vars) == 0:
        return [[]]
    r = potencia(vars[:-1])
    return r + [s + [vars[-1]] for s in r]

def selection_mnlogitm(y, X, vars, metrica):

    """
    Evalúa la métrica considerada para un conjunto de modelos.

    Parameters
    ----------
    y: vector de respuestas
    X: matriz de diseño saturada
    vars: selección de la matriz de diseño
    metrica: str
        Métrica utilizada para seleccionar el modelo. Debe ser una de las
        siguientes opciones: 'aic', 'bic_deviance'.

    Returns
    -------
    modelo: list
        modelo con el mejor valor de la métrica.
    """
    import statsmodels.api as sm
    # Evaluación
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    from sklearn.metrics import accuracy_score, classification_report
    
    valores = []

    for i in range(len(vars)):
        constante = ['const']
        vars_modelo = constante + vars[i]
        ajuste = sm.MNLogit(y, X[vars_modelo]).fit(method='lbfgs',maxiter=500)
        valores.append(round(getattr(ajuste, metrica),4))
        pos = valores.index(min(valores))
    return constante + vars[pos]


    
