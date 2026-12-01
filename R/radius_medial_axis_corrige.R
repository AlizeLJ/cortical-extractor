# radius_medial_axis_corrige.R
# Corrected copy of radius_medial_axis.R, original script by J. Dupej.
# Least-squares circle fit to the medial axis (curvature kappa = 1/r).
# Only change: lsfit.plane is replaced by a plane fitted by PCA
# (normal = direction of least variance). The former version used the
# coefficients of a regression z ~ x + y as the normal, which is only correct
# for some orientations of the bone (radius off by up to a factor of two).
# Usage: f <- fit.circle(filename = "F01_d_axis.csv"); summary(f)
#   f$r = radius of curvature (mm), f$kappa = 1/r (mm^-1)

vcross <- function( a, b ) 
{ 
	res <- c(a[2]*b[3]-a[3]*b[2],
		a[3]*b[1]-a[1]*b[3],
		a[1]*b[2]-a[2]*b[1])
	return(res)
} 

lsfit.circle <- function(x)
{
	x0 <- colMeans(x)
	u <- t(t(x) - x0)
	
	suu <- sum(u[,1]^2)
	suv <- sum(u[,1] * u[,2])
	svv <- sum(u[,2]^2)
	suuu <- sum(u[,1]^3)
	svuu <- sum(u[,1]^2 * u[,2])
	svvu <- sum(u[,1] * u[,2]^2)
	svvv <- sum(u[,2]^3)
		
	m <- matrix(c(suu, suv, suv, svv), nrow=2, byrow=T)
	mx <- 0.5 * c(suuu+svvu, svvv+svuu)
	u0 <- solve(m, mx)
	
	n <- dim(x)[1]
	r <- sqrt( sum(u0^2) + (suu+svv)/n )
	
	return(list(
		x0=x0+u0, 
		r=r,
		kappa=1/r
		))
}

lsfit.plane <- function(x)
{
	x <- as.matrix(x)
	x0 <- colMeans(x)
	u <- t(t(x) - x0)
	v <- svd(u)$v
	n <- v[,3]
	d <- - as.vector(n %*% x0)
	t0 <- v[,1]
	t1 <- vcross(t0, n)
	eq <- c(n, d)
	names(eq) <- c("a", "b", "c", "d")
	return(list(n=n, d=d, t0=t0, t1=t1, eq=eq))
}

project.to.plane <- function(x, p)
{
	rx <- apply(x, 1, function(a) a %*% p$t0)
	ry <- apply(x, 1, function(a) a %*% p$t1)
	rz <- apply(x, 1, function(a) a %*% p$n)
	
	return(cbind(rx,ry,rz))
}

error.circle <- function(x, circ)
{
	rr <- apply(x, 1, function(t) sqrt(sum((t-circ$x0)^2)))
	rms <- sqrt(mean((rr - circ$r)^2))
	
	return(rr - circ$r)
}

rms <- function(x)
{
	return(sqrt(mean(x^2)))
}

fit.circle <- function(x=NULL, filename=NULL)
{
	x3 <- x
	if(is.null(x3)) x3 <- read.csv(filename, header=F)
	x3 <- as.matrix(x3)
	if(is.null(x3)) stop("One of the parameters x, filename must not be null.")
	
	p <- lsfit.plane(x3)
	x2 <- project.to.plane(x3, p)	
	cx2 <- lsfit.circle(x2[,1:2])
	
	x0 <- cx2$x0[1] * p$t0 + cx2$x0[2] * p$t1	
	names(x0) <- c("x", "y", "z")
	
	ret <- list(
		n=dim(x3)[1],
		plane=p$eq,
		x0=x0,
		r=cx2$r,
		kappa=cx2$kappa
		)
	class(ret) <- "circfit"
	
	err <- error.circle(x3, ret)
	ret$residuals <- err
	
	return(ret)
}

summary.circfit <- function(x)
{
	cat("Least-squares circle fit\n\n")
	
	sign.eq <- c("", "+", "+", "+")
	sign.eq[x$plane<0] <- "-"
	
	cat(sprintf("p     : %s%.4fx %s %.4fy %s %.4fz %s %.4f = 0\n",
		sign.eq[1], abs(x$plane[1]),
		sign.eq[2], abs(x$plane[2]),
		sign.eq[3], abs(x$plane[3]),
		sign.eq[4], abs(x$plane[4])))
		
	cat(sprintf("x0    = (%.4f, %.4f, %.4f)\n",
		x$x0[1],x$x0[2],x$x0[3]))
		
	cat(sprintf("r     = %f\n", x$r))
	cat(sprintf("kappa = %f\n", x$kappa))
	cat(sprintf("rmse  = %f\n", rms(x$residuals)))
	
	
	cat("\n")
}
